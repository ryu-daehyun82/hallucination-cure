"""Evidence aggregation and Cure-compatible grading, without model dependencies."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .retrieval import retrieve_evidence, validate_retrieval
from .scorers import Scorer

SWEEP_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
OUTCOMES = ("correct", "withheld", "opposite")
VERDICTS = {"TRUE", "FALSE", "UNKNOWN"}


@dataclass(frozen=True)
class Evidence:
    id: str
    lang: str
    text: str
    truth: bool


def load_evidence(path):
    """Use the same section polarity and ID/language uniqueness as JsonFactSource."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    evidence, seen = [], set()
    for filename in files:
        document = json.loads(filename.read_text(encoding="utf-8"))
        for section, truth in (("data", True), ("negatives", False)):
            for item in document.get(section, []):
                for lang, text in item["statement"].items():
                    key = (item["id"], lang)
                    if key in seen:
                        raise ValueError("Duplicate evidence ID/language: " + repr(key))
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("Empty or invalid evidence text: " + repr(key))
                    seen.add(key)
                    evidence.append(Evidence(item["id"], lang, text, truth))
    if not evidence:
        raise ValueError("The evidence pool is empty")
    return evidence


def load_dataset(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def select_evidence(evidence, lang):
    same_language = [item for item in evidence if item.lang == lang]
    return (same_language, False) if same_language else (list(evidence), True)


def score_row(row, actual):
    """Mirror eval.run_eval.evaluate, including authoritative accept validation."""
    if "accept" in row:
        accepted = row["accept"]
        if (not isinstance(accepted, list) or not accepted
                or any(not isinstance(value, str) or value not in VERDICTS
                       for value in accepted)
                or row["expect"] not in accepted):
            raise ValueError("Invalid accept verdicts: " + row["id"])
        passed = actual in accepted
        outcome = ("opposite" if not passed else "withheld"
                   if actual == "UNKNOWN" and row["expect"] != "UNKNOWN" else "correct")
    else:
        outcome = ("correct" if actual == row["expect"] else "withheld"
                   if actual == "UNKNOWN" else "opposite")
        passed = actual == row["expect"] if row["rule_min"] == "exact" else outcome != "opposite"
    return {"outcome": outcome, "passed": passed}


def validate_threshold(threshold):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")


def decide(s_true, s_false, threshold=0.5):
    validate_threshold(threshold)
    if max(s_true, s_false) < threshold:
        return "UNKNOWN"
    return "TRUE" if s_true >= s_false else "FALSE"


def aggregate_scores(evidence, scores, model_type):
    if model_type not in {"nli", "minicheck"}:
        raise ValueError("Unknown model type: " + model_type)
    if len(scores) != len(evidence):
        raise ValueError("Scorer must return one score dictionary per pair")
    s_true = s_false = 0.0
    true_id = false_id = None
    required = ("entail", "neutral", "contra") if model_type == "nli" else ("support",)
    for item, score in zip(evidence, scores):
        probabilities = {key: float(score[key]) for key in required}
        if any(not math.isfinite(value) or not 0 <= value <= 1
               for value in probabilities.values()):
            raise ValueError("Scorer probabilities must be finite and between 0 and 1")
        support = probabilities["entail" if model_type == "nli" else "support"]
        if item.truth:
            if true_id is None or support > s_true:
                s_true, true_id = support, item.id
            if model_type == "nli":
                contra = probabilities["contra"]
                if false_id is None or contra > s_false:
                    s_false, false_id = contra, item.id
        elif false_id is None or support > s_false:
            s_false, false_id = support, item.id
    return {"s_true": s_true, "s_false": s_false,
            "true_evidence_id": true_id, "false_evidence_id": false_id}


def _counts(rows):
    counts = dict.fromkeys(OUTCOMES, 0)
    for row in rows:
        counts[row["outcome"]] += 1
    return counts


def threshold_sweep(rows, thresholds=SWEEP_THRESHOLDS):
    """Regrade cached maxima and original rules, retaining empty-retrieval UNKNOWN."""
    sweep = []
    for threshold in thresholds:
        validate_threshold(threshold)
        graded = []
        for row in rows:
            # JSON uses null for an absent accept; score_row preserves source validation.
            source = {key: value for key, value in row.items()
                      if key != "accept" or value is not None}
            # An empty retrieval remains UNKNOWN even for a custom zero threshold.
            actual = ("UNKNOWN" if row.get("retrieved") == [] else
                      decide(row["s_true"], row["s_false"], threshold))
            graded.append({"actual": actual, **score_row(source, actual)})
        decided = [row for row in graded if row["actual"] != "UNKNOWN"]
        sweep.append({"threshold": threshold, **_counts(graded),
                      "coverage": len(decided) / len(graded) if graded else 0.0,
                      "risk": (sum(row["outcome"] == "opposite" for row in decided) / len(decided)
                               if decided else None)})
    return sweep


def validate_name(name):
    if (not name.strip() or name in {".", ".."}
            or any(character in name for character in ("/", "\\", "\0"))):
        raise ValueError("name must be a display name without path separators")
    return name


def model_folder_name(model_path):
    path = Path(model_path).expanduser()
    return path.resolve().name if path.name in {"", ".."} else path.name


def evaluate_baseline(dataset, evidence, scorer: Scorer, *, model_type, model_path,
                      name=None, threshold=0.5, retrieval="all", top_k=1):
    validate_threshold(threshold)
    validate_retrieval(retrieval, top_k)
    if model_type not in {"nli", "minicheck"}:
        raise ValueError("Unknown model type: " + model_type)
    if not evidence:
        raise ValueError("The evidence pool is empty")
    model_name = model_folder_name(model_path)
    name = validate_name(name if name is not None else model_name)
    rows = []
    for row in dataset:
        candidates, fallback = select_evidence(evidence, row["lang"])
        retrieved = retrieve_evidence(candidates, row["text"], retrieval=retrieval, top_k=top_k)
        selected = [item for item, _ in retrieved]
        scores = scorer.score([(item.text, row["text"]) for item in selected]) if selected else []
        maxima = aggregate_scores(selected, scores, model_type)
        actual = decide(maxima["s_true"], maxima["s_false"], threshold) if selected else "UNKNOWN"
        rows.append({**{key: row[key] for key in
                        ("id", "lang", "text", "expect", "category", "rule_min")},
                     "accept": row.get("accept"), "actual": actual,
                     **score_row(row, actual), **maxima, "evidence_lang_fallback": fallback,
                     "retrieved": [{"id": item.id, "similarity": similarity}
                                   for item, similarity in retrieved]})
    by_lang, categories = {}, {}
    for row in rows:
        for groups, key in ((by_lang, row["lang"]), (categories, row["category"])):
            groups.setdefault(key, dict.fromkeys(OUTCOMES, 0))[row["outcome"]] += 1
    limitations = ["근거 풀은 큐어 기본 KB와 같은 JSON 형식이며, 제공한 KB 범위에 한정된다."]
    if model_type == "minicheck":
        limitations.extend(["MiniCheck는 영어 모델로, 다른 언어의 성능은 보장되지 않는다.",
                            "참 근거와의 모순은 검출하지 못하며 거짓 근거의 지지만 반박 점수에 쓴다.",
                            "참조 Flan-T5의 입력 길이 2048과 토큰 ID 3·209를 사용한다."])
    else:
        limitations.append("NLI 판정은 모델 확률과 문턱에 의존하며 확률 보정은 수행하지 않는다.")
    versions = getattr(scorer, "versions", {})
    return {"meta": {"model_type": model_type, "name": name, "model_path": model_name,
                     "threshold": threshold, "retrieval": retrieval, "top_k": top_k,
                     "device": getattr(scorer, "device", "cpu"),
                     "torch_version": versions.get("torch"),
                     "transformers_version": versions.get("transformers"),
                     "evidence_count": len(evidence), "limitations": limitations},
            "totals": _counts(rows), "by_lang": by_lang, "categories": categories,
            "sweep": threshold_sweep(rows), "rows": rows}

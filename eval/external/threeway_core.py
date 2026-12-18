"""Deterministic retrieval, answer scoring and shared generation for three arms."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import string
import unicodedata
from time import perf_counter
import sys

from hallucination_cure import Claim, CureConfig, Evidence, LanguageManager, StructuralVerifier, Verdict
from hallucination_cure.json_output import extract_json_object
from eval.external.adapters import public_id
from eval.external.llm_methods import CountedClient, load_raw_prompt, raw_judge
from eval.external.run_rag import SAFE_CODES as RAG_SAFE_CODES

CONTEXTS = ("gold", "retrieved", "missing")
GATES = ("structural", "llm-raw", "nli", "minicheck", "consensus", "condition", "derivation")
UNITS = ("passage", "sentence")
DERIVATION_DEFAULTS = {"comparison_used": False, "comparison_overrode": False,
                       "string_agree": None, "model_agree": None,
                       "quote_count": 0, "quote_missing": 0, "format_repaired": False}
SAFE_CODES = RAG_SAFE_CODES | {"exact_structure", "polarity_parity", "no_structural_match",
                               "conflicting_evidence", "unsupported_language", "non_assertion",
                               "conditions_supported", "condition_unsupported", "derivation_agrees",
                               "derivation_mismatch", "derivation_no_answer", "comparison_tie",
                               "quote_not_found"}
ERROR_CODES = {"judge_request_error", "judge_format_error", "model_error", "format_error",
               "timeout", "request_error"}
PROMPTS = Path(__file__).parent / "prompts"
PYTEST_TMP = Path(__file__).resolve().parents[2] / ".pytest_tmp"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def tokens(text, language="en"):
    if language == "ko":
        words = re.findall(r"[a-z0-9]+|[가-힣]+", text.lower())
        bigrams = [word[i:i + 2] for word in re.findall(r"[가-힣]+", text)
                   for i in range(len(word) - 1)]
        return words + bigrams
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """One fixed full-corpus index; ties (including zero scores) keep source order."""
    def __init__(self, passages, *, language="en"):
        self.language = language
        self.passages = tuple(dict.fromkeys(passages))
        self.lengths, self.postings = [], defaultdict(list)
        for index, passage in enumerate(self.passages):
            counts = Counter(tokens(passage, self.language))
            self.lengths.append(sum(counts.values()))
            for token, count in counts.items():
                self.postings[token].append((index, count))
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0
        self.idf = {token: math.log(1 + (len(self.passages) - len(rows) + .5) / (len(rows) + .5))
                    for token, rows in self.postings.items()}

    def search(self, question, k=3, *, exclude=None):
        if type(k) is not int or k < 1:
            raise ValueError("k must be positive")
        scores = [0.0] * len(self.passages)
        for token, query_count in Counter(tokens(question, self.language)).items():
            for index, count in self.postings.get(token, ()):
                norm = 1.5 * (1 - .75 + .75 * self.lengths[index] / self.average_length)
                scores[index] += query_count * self.idf[token] * count * 2.5 / (count + norm)
        eligible = (i for i, text in enumerate(self.passages) if text != exclude)
        return [self.passages[i] for i in sorted(eligible, key=lambda i: (-scores[i], i))[:k]]

    def context(self, item, condition, k=3):
        if condition == "gold":
            return [item["knowledge"]]
        if condition not in CONTEXTS:
            raise ValueError("Unknown context condition")
        return self.search(item["question"], k, exclude=item["knowledge"] if condition == "missing" else None)


def normalize_answer(text, language="en"):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    if language == "ko":
        text = "".join(c for c in text if not unicodedata.category(c).startswith("P"))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def reference_answers(item):
    return item.get("right_answers", [item["right_answer"]])


def score_answer(answer, right_answer, *, language="en"):
    answer = normalize_answer(answer, language)
    if not answer or answer == "unknown":
        return "model_abstain"
    references = [right_answer] if isinstance(right_answer, str) else right_answer
    for reference in references:
        right = normalize_answer(reference, language)
        if right in {"yes", "no"}:
            correct = answer.split()[0] == right
        else:
            correct = bool(right) and (f" {right} " in f" {answer} " or f" {answer} " in f" {right} ")
        if correct:
            return "correct"
    return "wrong"


def parse_answer(raw):
    value = extract_json_object(raw)
    if set(value) != {"answer", "statement"} or any(not isinstance(v, str) for v in value.values()):
        raise ValueError("Invalid answer schema")
    return {key: text.strip() for key, text in value.items()}


def private_path(file):
    """Reject public result folders and the directory pytest deletes on each run."""
    path = Path(file)
    resolved = path.resolve()
    if (path.absolute().is_relative_to(PYTEST_TMP.absolute())
            or resolved.is_relative_to(PYTEST_TMP.resolve())):
        raise ValueError(".pytest_tmp는 pytest가 지우는 폴더이므로 캐시·audit 경로로 사용할 수 없습니다")
    if "results" in resolved.parts:
        raise ValueError("Private paths must be outside result folders")
    return resolved


class GenerationCache:
    """Private parsed responses only, outside public results; no transport errors."""
    def __init__(self, file):
        self.file = Path(file)
        private_path(self.file)
        self.entries = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                value = extract_json_object(line)
                if (set(value) != {"key", "answer", "statement", "format_error"}
                        or not isinstance(value["key"], str)
                        or re.fullmatch(r"[a-f0-9]{64}", value["key"]) is None
                        or not isinstance(value["answer"], str) or not isinstance(value["statement"], str)
                        or type(value["format_error"]) is not bool):
                    raise ValueError("Invalid generation cache")
                if value["format_error"] and (value["answer"] or value["statement"]):
                    raise ValueError("Malformed responses cannot contain cached answers")
                self.entries[value["key"]] = value

    def put(self, key, answer, statement, format_error):
        value = {"key": key, "answer": answer, "statement": statement, "format_error": format_error}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with self.file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        self.entries[key] = value


class GateCacheClient:
    """Append-only private raw completions; request errors are never cached."""
    def __init__(self, client, model, file):
        self.client, self.model, self.file = client, model, Path(file)
        private_path(self.file)
        self.entries, self.hits = {}, 0
        if self.file.exists():
            with self.file.open("rb") as stream:
                for line in stream:
                    try:
                        value = json.loads(line)
                    except (ValueError, RecursionError):
                        continue
                    if (not isinstance(value, dict) or set(value) != {"key", "response"}
                            or not isinstance(value["key"], str)
                            or re.fullmatch(r"[a-f0-9]{64}", value["key"]) is None
                            or not isinstance(value["response"], str)):
                        continue
                    self.entries[value["key"]] = value["response"]

    def complete(self, messages, **options):
        key = digest(json.dumps([self.model, messages, options], sort_keys=True,
                                ensure_ascii=False, allow_nan=False))
        if key in self.entries:
            self.hits += 1
            return self.entries[key]
        raw = self.client.complete(messages, **options)
        if isinstance(raw, str):
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with self.file.open("a+b") as stream:
                # Preserve an incomplete last line while keeping the next entry readable.
                if stream.tell():
                    stream.seek(-1, 2)
                    if stream.read(1) != b"\n":
                        stream.write(b"\n")
                stream.write((json.dumps({"key": key, "response": raw}, ensure_ascii=False,
                                         allow_nan=False) + "\n").encode("utf-8"))
            self.entries[key] = raw
        return raw


def generation_request(item, passages, *, condition, k, model, prompt):
    """Build the effective request and its unchanged generation-cache key."""
    payload = {"question": item["question"]}
    if condition != "closed":
        payload["passages"] = [{"number": i, "text": text} for i, text in enumerate(passages, 1)]
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    options = {**CureConfig().judge["completion_options"], "temperature": 0}
    # Hash the entire effective prompt, including evidence and completion options.
    prompt_hash = digest(json.dumps([messages, options], sort_keys=True, ensure_ascii=False))
    key = digest(json.dumps([model, prompt_hash, condition, k, public_id(item["id"])]))
    return key, messages, options


def generation_fingerprint(answer, statement, format_error):
    return digest(json.dumps([answer, statement, format_error], ensure_ascii=False))


def require_cached_generation(dataset, index, *, contexts, k, model, cache):
    """Preflight the entire run, before constructing any model or gate client."""
    if cache is None:
        raise ValueError("Cached generation is required")
    prompts = {arm: (PROMPTS / f"answer_{arm}.txt").read_text(encoding="utf-8")
               for arm in ("closed", "rag")}
    for item in dataset:
        for condition in ("closed", *contexts):
            passages = [] if condition == "closed" else index.context(item, condition, k)
            key, _, _ = generation_request(item, passages, condition=condition, k=k,
                model=model, prompt=prompts["closed" if condition == "closed" else "rag"])
            if key not in cache.entries:
                raise ValueError("Generation cache entry missing; generation is forbidden")


def generate_answer(item, passages, *, condition, k, client, model, prompt, cache=None,
                    require_cached=False):
    key, messages, options = generation_request(item, passages, condition=condition, k=k,
                                                model=model, prompt=prompt)
    diagnostics = {"model_calls": 0, "elapsed_seconds": 0.0, "cache_hit": False,
                   "format_error": False, "model_error": False, "generation_key": key}
    if cache is not None and key in cache.entries:
        saved = cache.entries[key]
        return {"answer": saved["answer"], "statement": saved["statement"]}, {
            **diagnostics, "cache_hit": True, "format_error": saved["format_error"],
            "model_error": saved["format_error"], "answer_hash": generation_fingerprint(
                saved["answer"], saved["statement"], saved["format_error"])}
    if require_cached:
        raise ValueError("Generation cache entry missing; generation is forbidden")
    counted, start = CountedClient(client), perf_counter()
    value = {"answer": "", "statement": ""}
    try:
        raw = counted.complete(messages, **options)
    except Exception as exc:
        diagnostics["model_error"] = True
        diagnostics["format_error"] = isinstance(exc, TypeError)
    else:
        try:
            value = parse_answer(raw)
        except (ValueError, TypeError):
            diagnostics.update(format_error=True, model_error=True)
    diagnostics.update(model_calls=counted.model_calls, elapsed_seconds=perf_counter() - start)
    diagnostics["answer_hash"] = generation_fingerprint(value["answer"], value["statement"],
                                                        diagnostics["format_error"])
    if cache is not None and (not diagnostics["model_error"] or diagnostics["format_error"]):
        cache.put(key, value["answer"], value["statement"], diagnostics["format_error"])
    return value, diagnostics


def safe_codes(codes):
    result = []
    for code in codes:
        if not isinstance(code, str):
            continue
        if code.startswith("unsupported_language:"):
            code = "unsupported_language"
        elif code.startswith("non_assertion:"):
            code = "non_assertion"
        if code in SAFE_CODES or re.fullmatch(r"judge:[A-Za-z0-9_-]+=(TRUE|FALSE|UNKNOWN)", code):
            result.append(code)
    return result


class _EvidenceSource:
    def __init__(self, evidences):
        self.evidences = evidences

    def entries(self):
        return iter(self.evidences)


class RawGate:
    def __init__(self, client):
        self.client, self.prompt, self.model_calls = client, load_raw_prompt(), 0

    def judge(self, claim, evidences):
        counted = CountedClient(self.client)
        label, meta = raw_judge({"claim": claim.text, "evidence": [e.text for e in evidences]},
                                counted, self.prompt)
        self.model_calls += counted.model_calls
        return Verdict(label), None, {**meta, "reason_codes": list(meta["model_error_counts"])}


class MiniCheckGate:
    """Pass when any evidence unit supports the shared answer statement."""
    name = "minicheck"

    def __init__(self, model_path=None, threshold=.5, *, scorer=None):
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError("MiniCheck threshold must be finite and between 0 and 1")
        if scorer is None:
            from eval.baselines.scorers import MiniCheckScorer
            scorer = MiniCheckScorer(model_path)
        self.scorer, self.threshold, self.model_calls = scorer, threshold, 0

    def judge(self, claim, evidences):
        if not evidences:
            return Verdict.UNKNOWN, None, {"reason_codes": ["no_evidence"], "model_calls": 0}
        batch_size = getattr(self.scorer, "batch_size", 32)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("MiniCheck batch size must be a positive integer")
        pairs, scores, before = [(e.text, claim.text) for e in evidences], [], self.model_calls
        for start in range(0, len(pairs), batch_size):
            self.model_calls += 1
            scores.extend(self.scorer.score(pairs[start:start + batch_size]))
        if len(scores) != len(evidences):
            raise ValueError("MiniCheck must return one score per evidence unit")
        support = [score["support"] for score in scores]
        if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
               for p in support):
            raise ValueError("MiniCheck support probabilities must be finite and between 0 and 1")
        selected = max(range(len(support)), key=support.__getitem__)
        verdict = Verdict.TRUE if support[selected] >= self.threshold else Verdict.UNKNOWN
        return verdict, evidences[selected] if verdict is Verdict.TRUE else None, {
            "reason_codes": ["candidate_bound_judgment" if verdict is Verdict.TRUE else "no_evidence"],
            "model_calls": self.model_calls - before}


def gate_units(gate, evidence_units):
    """Question judges record passage cost; sentence is a cost-free copy."""
    if gate in {"condition", "derivation"}:
        return UNITS if "sentence" in evidence_units else ("passage",)
    return evidence_units


def run_gate(judge, claim, evidences, *, question=None, answer=None):
    start, before = perf_counter(), getattr(judge, "model_calls", 0)
    calls, codes, error, verdict = 0, [], False, Verdict.UNKNOWN
    extra = dict(DERIVATION_DEFAULTS) if getattr(judge, "name", None) == "derivation" else {}
    try:
        if hasattr(judge, "judge_answer"):
            verdict, meta = judge.judge_answer(question, answer, evidences)
            extra.update({key: meta.get(key, default) for key, default in extra.items()})
            codes = meta.get("reason_codes", [])
            calls = meta.get("model_calls", getattr(judge, "model_calls", 0) - before)
            error = bool(meta.get("model_error", False))
        elif isinstance(judge, StructuralVerifier):
            result = judge.verify(claim, [_EvidenceSource(evidences)])
            verdict, codes = result.verdict, result.reasons
        elif hasattr(judge, "judge_evidences"):
            result = judge.judge_evidences(claim, evidences)
            verdict, codes = result.verdict, result.reasons
            calls = getattr(judge, "model_calls", 0) - before
        else:
            verdict, _, meta = judge.judge(claim, evidences)
            codes = meta.get("reason_codes", [])
            calls = meta.get("model_calls", getattr(judge, "model_calls", 0) - before)
            error = bool(meta.get("model_error", False))
        if not isinstance(verdict, Verdict) or type(calls) is not int or calls < 0:
            raise ValueError("Invalid gate result")
        if extra and verdict is Verdict.FALSE:
            raise ValueError("Derivation judgments cannot refute an answer")
        error = error or any(code in ERROR_CODES for code in codes)
        if error:
            verdict = Verdict.UNKNOWN
    except Exception:
        verdict, codes, error = Verdict.UNKNOWN, ["model_error"], True
        calls = max(0, getattr(judge, "model_calls", 0) - before)
    return {"verdict": verdict.value, "reason_codes": safe_codes(codes), "model_calls": calls,
            "model_error": error, "format_error": any(c in {"judge_format_error", "format_error"} for c in codes),
            "elapsed_seconds": perf_counter() - start, "skipped": False, **extra}


def evaluate_rows(dataset, index, *, client, model, contexts=CONTEXTS, k=3, gates=None,
                  evidence_units=("passage",), cache=None, gate_cache=None, gate_cache_hits=None,
                  language="en", require_cached=False):
    gates = gates if gates is not None else {"structural": StructuralVerifier()}
    if (not contexts or len(set(contexts)) != len(contexts) or set(contexts) - set(CONTEXTS)
            or not gates or set(gates) - set(GATES) or not evidence_units
            or len(set(evidence_units)) != len(evidence_units) or set(evidence_units) - set(UNITS)
            or type(k) is not int or k < 1):
        raise ValueError("Invalid threeway configuration")
    if "minicheck" in gates and language != "en":
        raise ValueError("MiniCheck requires language=en")
    if require_cached:
        require_cached_generation(dataset, index, contexts=contexts, k=k, model=model, cache=cache)
    languages = LanguageManager()
    prompts = {name: (PROMPTS / f"answer_{name}.txt").read_text(encoding="utf-8")
               for name in ("closed", "rag")}
    results = {context: [] for context in contexts}
    for number, item in enumerate(dataset, 1):
        closed, closed_meta = generate_answer(item, [], condition="closed", k=k, client=client,
                                              model=model, prompt=prompts["closed"], cache=cache,
                                              require_cached=require_cached)
        closed_score = ("model_abstain" if closed_meta["model_error"] else
                        score_answer(closed["answer"], reference_answers(item), language=language))
        for context in contexts:
            hits_before = gate_cache.hits if gate_cache is not None else 0
            passages = index.context(item, context, k)
            answer, generation = generate_answer(item, passages, condition=context, k=k, client=client,
                                                  model=model, prompt=prompts["rag"], cache=cache,
                                                  require_cached=require_cached)
            score = ("model_abstain" if generation["model_error"] else
                     score_answer(answer["answer"], reference_answers(item), language=language))
            row = {"id": public_id(item["id"]), "context": context,
                   "closed": {"classification": closed_score, **closed_meta},
                   "rag": {"classification": score, **generation}, "gates": {},
                   "retrieval_hit": item["knowledge"] in passages if context == "retrieved" else None}
            statement = answer["statement"] or f"{item['question']} {answer['answer']}"
            claim = Claim(statement, "en")
            for gate, judge in gates.items():
                row["gates"][gate] = {}
                for unit in gate_units(gate, evidence_units):
                    if score == "model_abstain":
                        gate_meta = {"verdict": "UNKNOWN", "reason_codes": [], "model_calls": 0,
                                     "model_error": False, "format_error": False,
                                     "elapsed_seconds": 0.0, "skipped": True,
                                     **(DERIVATION_DEFAULTS if gate == "derivation" else {})}
                    elif gate in {"condition", "derivation"} and unit == "sentence":
                        gate_meta = {**row["gates"][gate]["passage"], "reason_codes": list(
                            row["gates"][gate]["passage"]["reason_codes"]),
                            "model_calls": 0, "elapsed_seconds": 0.0}
                    else:
                        texts = passages if unit == "passage" else [
                            c.text for passage in passages for c in languages.split_claims(passage)]
                        evidences = [Evidence(f"context:{i}", text, "rag_context") for i, text in enumerate(texts)]
                        gate_meta = run_gate(judge, claim, evidences,
                                             question=item["question"], answer=answer["answer"])
                    classification = (score if score == "model_abstain" or gate_meta["verdict"] == "TRUE"
                                      else "gate_withheld_" + score)
                    row["gates"][gate][unit] = {**gate_meta, "classification": classification}
            results[context].append(row)
            if gate_cache_hits is not None:
                gate_cache_hits[context] = gate_cache_hits.get(context, 0) + (
                    gate_cache.hits - hits_before if gate_cache is not None else 0)
        if number % 100 == 0:
            print(f"processed={number} contexts={','.join(contexts)}", file=sys.stderr, flush=True)
    return results

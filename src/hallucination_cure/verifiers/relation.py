"""Independent relation judges. Optional model libraries are imported on construction only."""
import json
import math
from pathlib import Path
from typing import Protocol, Sequence

from ..config import CureConfig, data_resource
from ..types import Claim, Evidence, Verdict
from ..json_output import extract_json_object


class RelationJudge(Protocol):
    """Return an evidence-registration-aware verdict, selected evidence and diagnostics."""
    name: str

    def judge(self, claim: Claim, evidences: Sequence[Evidence]) -> tuple[Verdict, Evidence | None, dict]: ...


def registered_relation(relation, evidence):
    """Legacy/quote contract: contradicting a false statement is never proof."""
    if relation is Verdict.UNKNOWN or evidence is None:
        return Verdict.UNKNOWN
    if evidence.truth:
        return relation
    return Verdict.FALSE if relation is Verdict.TRUE else Verdict.UNKNOWN


class LLMRelationJudge:
    name = "llm"

    def __init__(self, client, config=None):
        self.client = client
        self.config = config or CureConfig()
        self.prompt = data_resource("prompts/judge_relation.txt").read_text(encoding="utf-8")
        self.model_calls = 0

    def judge(self, claim, evidences):
        if not evidences:
            return Verdict.UNKNOWN, None, {"reason_codes": ["no_evidence"], "model_calls": 0}
        meta = {"reason_codes": [], "model_calls": 1}
        self.model_calls += 1
        try:
            raw = self.client.complete([
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": json.dumps({"claim": claim.text, "evidence": [
                    {"number": i, "text": e.text} for i, e in enumerate(evidences, 1)]},
                    ensure_ascii=False)}], **self.config.judge["completion_options"])
        except Exception as exc:
            meta.update(reason_codes=["judge_request_error"], error_type=type(exc).__name__)
            return Verdict.UNKNOWN, None, meta
        try:
            response = extract_json_object(raw)
            labels = {"SUPPORTED": Verdict.TRUE, "REFUTED": Verdict.FALSE,
                      "NOT_ENOUGH_INFO": Verdict.UNKNOWN}
            if (not isinstance(response, dict) or set(response) - {"label", "evidence_id"}
                    or not isinstance(response.get("label"), str) or response["label"] not in labels):
                raise ValueError
            relation = labels[response["label"]]
            if relation is Verdict.UNKNOWN:
                return relation, None, {**meta, "reason_codes": ["no_evidence"]}
            number = response.get("evidence_id")
            if number is None and len({e.truth for e in evidences}) == 1:
                # Label-only responses have an unambiguous registration polarity.
                evidence = evidences[0]
            elif type(number) is int and 1 <= number <= len(evidences):
                evidence = evidences[number - 1]
            else:
                raise ValueError
        except (ValueError, TypeError):
            return Verdict.UNKNOWN, None, {**meta, "reason_codes": ["judge_format_error"]}
        verdict = registered_relation(relation, evidence)
        meta["reason_codes"] = (["refuted_false_evidence_is_not_proof"]
                                if verdict is Verdict.UNKNOWN else ["candidate_bound_judgment"])
        # A label over several candidates does not identify a correction sentence.
        selected = evidence if number is not None or len(evidences) == 1 else None
        return verdict, selected, meta


def nli_label_indices(id2label):
    aliases = {"entail": "entail", "entailment": "entail", "neutral": "neutral",
               "contra": "contra", "contradiction": "contra"}
    indices = {}
    try:
        for index, label in id2label.items():
            key = aliases[str(label).strip().casefold()]
            if key in indices:
                raise ValueError
            indices[key] = int(index)
        if set(indices) != {"entail", "neutral", "contra"} or set(indices.values()) != {0, 1, 2}:
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Cannot map config.id2label to entail/neutral/contra") from exc
    return indices


class NLIJudge:
    name = "nli"

    def __init__(self, model_path=None, threshold=0.5, *, model=None, tokenizer=None,
                 torch_module=None, device=None, batch_size=32):
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError("nli_threshold must be finite and between 0 and 1")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.threshold, self.batch_size, self.model_calls = threshold, batch_size, 0
        if model is None or tokenizer is None:
            if not model_path or not Path(model_path).expanduser().is_dir():
                raise ValueError("NLI requires nli_model_path pointing to an existing local model directory; "
                                 "set nli_model_path (CLI: --nli-model-path). No model is downloaded.")
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("NLI requires optional dependencies: install hallucination-cure[nli] "
                                   "in your execution environment; no automatic install/download.") from exc
            torch_module = torch
            path = str(Path(model_path).expanduser().resolve())
            opts = {"local_files_only": True, "trust_remote_code": False}
            tokenizer = AutoTokenizer.from_pretrained(path, **opts)
            model = AutoModelForSequenceClassification.from_pretrained(path, **opts)
        if torch_module is None:
            raise ValueError("Injected NLI model/tokenizer require torch_module (a fake runtime is supported)")
        self.torch, self.model, self.tokenizer = torch_module, model, tokenizer
        mps = getattr(getattr(self.torch, "backends", None), "mps", None)
        self.device = device or ("mps" if mps is not None and mps.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.indices = nli_label_indices(model.config.id2label)

    def judge(self, claim, evidences):
        if not evidences:
            return Verdict.UNKNOWN, None, {"reason_codes": ["no_evidence"], "model_calls": 0}
        scores = []
        calls_before = self.model_calls
        for start in range(0, len(evidences), self.batch_size):
            batch = evidences[start:start + self.batch_size]
            inputs = self.tokenizer([e.text for e in batch], [claim.text] * len(batch),
                                    padding=True, truncation=True, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.no_grad():
                self.model_calls += 1
                rows = self.model(**inputs).logits.softmax(dim=-1).cpu().tolist()
            if len(rows) != len(batch):
                raise ValueError("NLI model must return one probability row per evidence")
            scores.extend({key: row[index] for key, index in self.indices.items()} for row in rows)
        maxima = {Verdict.TRUE: (0.0, None), Verdict.FALSE: (0.0, None)}
        for evidence, score in zip(evidences, scores):
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in score.values()):
                raise ValueError("NLI probabilities must be finite and between 0 and 1")
            for relation, key in ((Verdict.TRUE, "entail"), (Verdict.FALSE, "contra")):
                verdict = registered_relation(relation, evidence)
                if verdict is Verdict.UNKNOWN:
                    continue
                value, selected = maxima[verdict]
                if selected is None or score[key] > value:
                    maxima[verdict] = score[key], evidence
        st, sf = maxima[Verdict.TRUE][0], maxima[Verdict.FALSE][0]
        verdict = (Verdict.UNKNOWN if max(st, sf) < self.threshold else
                   Verdict.TRUE if st >= sf else Verdict.FALSE)
        evidence = maxima[verdict][1] if verdict is not Verdict.UNKNOWN else None
        return verdict, evidence, {"s_true": st, "s_false": sf,
                                   "reason_codes": ["no_evidence" if verdict is Verdict.UNKNOWN
                                                    else "candidate_bound_judgment"],
                                   "model_calls": self.model_calls - calls_before}

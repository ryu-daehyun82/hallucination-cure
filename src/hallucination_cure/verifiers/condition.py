"""Question-aware judge; its distinct input contract is not wired into Cure.check."""
import json
from typing import Sequence

from ..config import CureConfig, data_resource
from ..json_output import extract_json_object
from ..types import Evidence, Verdict


class QuestionConditionJudge:
    name = "condition"

    def __init__(self, client, config=None):
        self.client = client
        self.config = config or CureConfig()
        self.prompt = data_resource("prompts/condition_check.txt").read_text(encoding="utf-8")
        self.model_calls = 0

    def judge_answer(self, question: str, answer: str,
                     evidences: Sequence[Evidence]) -> tuple[Verdict, dict]:
        meta = {"reason_codes": [], "model_calls": 0, "condition_count": 0,
                "unsupported_count": 0}
        if not evidences:
            return Verdict.UNKNOWN, {**meta, "reason_codes": ["no_evidence"]}
        if not question.strip() or not answer.strip():
            return Verdict.UNKNOWN, {**meta, "reason_codes": ["not_a_claim"]}
        payload = {"question": question, "proposed_answer": answer, "passages": [
            {"number": i, "text": evidence.text} for i, evidence in enumerate(evidences, 1)]}
        options = {**self.config.judge["completion_options"], "temperature": 0}
        meta["model_calls"] = 1
        self.model_calls += 1
        try:
            raw = self.client.complete([
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], **options)
        except Exception:
            return Verdict.UNKNOWN, {**meta, "reason_codes": ["judge_request_error"]}
        try:
            value = extract_json_object(raw)
            if set(value) != {"conditions", "all_supported"} or type(value["all_supported"]) is not bool:
                raise ValueError("Invalid condition judgment")
            conditions = value["conditions"]
            if not isinstance(conditions, list) or not conditions:
                raise ValueError("Expected at least one condition")
            for condition in conditions:
                if (not isinstance(condition, dict) or set(condition) != {"text", "supported"}
                        or not isinstance(condition["text"], str) or not condition["text"].strip()
                        or type(condition["supported"]) is not bool):
                    raise ValueError("Invalid condition")
            if value["all_supported"] != all(c["supported"] for c in conditions):
                raise ValueError("Inconsistent condition summary")
        except (ValueError, TypeError, RecursionError):
            return Verdict.UNKNOWN, {**meta, "reason_codes": ["judge_format_error"]}
        meta.update(condition_count=len(conditions),
                    unsupported_count=sum(not c["supported"] for c in conditions))
        if value["all_supported"]:
            return Verdict.TRUE, {**meta, "reason_codes": ["conditions_supported"]}
        return Verdict.UNKNOWN, {**meta, "reason_codes": ["condition_unsupported"]}

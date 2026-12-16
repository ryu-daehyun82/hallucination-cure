"""Derive without seeing the candidate, then check quotes and compute comparisons."""
from datetime import date
from fractions import Fraction
import json
import math
import re
import string
from typing import Sequence
import unicodedata

from ..config import CureConfig, data_resource
from ..json_output import extract_json_object
from ..types import Evidence, Verdict
from .quote_check import normalize_quote


DERIVATION_SCHEMA = {
    "type": "object",
    "properties": {
        "asked_for": {"type": "string"},
        "steps": {
            "type": "array", "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "finding": {"type": "string"},
                    "passage": {"type": "integer"},
                    "quote": {"type": "string"},
                },
                "required": ["finding", "passage", "quote"],
                "additionalProperties": False,
            },
        },
        "comparison": {"anyOf": [
            {"type": "null"},
            {
                "type": "object",
                "properties": {
                    "operator": {"type": "string", "enum": ["max", "min"]},
                    "items": {
                        "type": "array", "minItems": 2,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "value": {"anyOf": [
                                    {"type": "number"}, {"type": "string"},
                                    {
                                        "type": "object",
                                        "properties": {
                                            "from": {"anyOf": [{"type": "number"}, {"type": "string"}]},
                                            "to": {"anyOf": [{"type": "number"}, {"type": "string"}]},
                                        },
                                        "required": ["from", "to"],
                                        "additionalProperties": False,
                                    },
                                ]},
                            },
                            "required": ["name", "value"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["operator", "items"],
                "additionalProperties": False,
            },
        ]},
        "final_answer": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["asked_for", "steps", "comparison", "final_answer"],
    "additionalProperties": False,
}


def _answer_tokens(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(c for c in text if c not in string.punctuation
                   and not unicodedata.category(c).startswith("P"))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _answers_agree(left, right):
    left, right = _answer_tokens(left), _answer_tokens(right)
    a, b = set(left.split()), set(right.split())
    return left == right or bool(a and a <= b) or bool(b and b <= a)


def _quote_found(quote, passage):
    quote = re.sub(r"""^[\s"'“”‘’「」]+|[\s"'“”‘’「」]+$""", "", quote)
    fragments = [normalize_quote(part) for part in re.split(r"\[\.\.\.\]|\.\.\.|…", quote)]
    fragments = [part for part in fragments if part]
    normalized = normalize_quote(passage)
    return bool(fragments) and all(part in normalized for part in fragments)


def _scalar(value):
    if type(value) in (int, float):
        if type(value) is float and not math.isfinite(value):
            raise ValueError("Nonfinite comparison value")
        # Exact decimal arithmetic also avoids overflow and floating-point ties.
        return "number", Fraction(str(value))
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}(?:-[0-9]{2}){0,2}", value):
        parts = [int(part) for part in value.split("-")]
        # Partial ISO dates denote the first day of their year/month.
        return "date", date(*(parts + [1] * (3 - len(parts))))
    raise ValueError("Expected a finite number or ISO date")


def _comparison_value(value):
    if not isinstance(value, dict):
        return _scalar(value)
    if set(value) != {"from", "to"}:
        raise ValueError("Invalid interval")
    start_kind, start = _scalar(value["from"])
    end_kind, end = _scalar(value["to"])
    if start_kind != end_kind:
        raise ValueError("Mixed interval types")
    difference = end - start
    return "number", difference.days if start_kind == "date" else difference


def _repair_step_closing_order(raw):
    """Swap one reversed step/array ending, leaving string contents untouched."""
    if not isinstance(raw, str):
        return None
    ending = re.compile(r'\s*(\])\s*(\})(?=\s*,\s*"comparison"\s*:)')
    in_string, escaped, candidate = False, False, None
    for index, char in enumerate(raw):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
                match = ending.match(raw, index + 1)
                if match is not None:
                    if candidate is not None:
                        return None
                    candidate = match.start(1), match.start(2)
        elif char == '"':
            in_string = True
    if candidate is None:
        return None
    left, right = candidate
    return raw[:left] + "}" + raw[left + 1:right] + "]" + raw[right + 1:]


def _parse_derivation(raw, *, meta=None):
    if meta is not None:
        meta["format_repaired"] = False
    try:
        value = extract_json_object(raw)
    except ValueError as original_error:
        repaired = _repair_step_closing_order(raw)
        if repaired is None:
            raise
        try:
            value = extract_json_object(repaired)
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise original_error from None
        if meta is not None:
            meta["format_repaired"] = True
    if (set(value) != {"asked_for", "steps", "comparison", "final_answer"}
            or not isinstance(value["asked_for"], str) or not value["asked_for"].strip()
            or not isinstance(value["steps"], list) or not value["steps"]
            or (value["final_answer"] is not None and
                (not isinstance(value["final_answer"], str) or not value["final_answer"].strip()))):
        raise ValueError("Invalid derivation")
    for step in value["steps"]:
        if (not isinstance(step, dict) or set(step) != {"finding", "passage", "quote"}
                or type(step["passage"]) is not int
                or any(not isinstance(step[key], str) or not step[key].strip()
                       for key in ("finding", "quote"))):
            raise ValueError("Invalid derivation step")
    comparison, scores = value["comparison"], []
    if comparison is not None:
        if (not isinstance(comparison, dict) or set(comparison) != {"operator", "items"}
                or comparison["operator"] not in ("max", "min")
                or not isinstance(comparison["items"], list) or len(comparison["items"]) < 2):
            raise ValueError("Invalid comparison")
        names, kinds = set(), set()
        for item in comparison["items"]:
            if (not isinstance(item, dict) or set(item) != {"name", "value"}
                    or not isinstance(item["name"], str) or not item["name"].strip()
                    or item["name"] in names):
                raise ValueError("Invalid comparison item")
            names.add(item["name"])
            kind, score = _comparison_value(item["value"])
            kinds.add(kind)
            scores.append(score)
        if len(kinds) != 1:
            raise ValueError("Mixed comparison types")
    return value, scores


class QuestionDerivationJudge:
    name = "derivation"

    def __init__(self, client, config=None, equivalence=True, require_quotes=True,
                 structured_output=False):
        self.client = client
        self.config = config or CureConfig()
        self.equivalence = equivalence
        self.require_quotes = require_quotes
        self.structured_output = structured_output
        self.prompt = data_resource("prompts/derivation.txt").read_text(encoding="utf-8")
        self.equivalence_prompt = data_resource("prompts/answer_equivalence.txt").read_text(encoding="utf-8")
        self.model_calls = 0

    def judge_answer(self, question: str, answer: str,
                     evidences: Sequence[Evidence]) -> tuple[Verdict, dict]:
        meta = {"reason_codes": [], "model_calls": 0, "step_count": 0,
                "quote_count": 0, "quote_missing": 0,
                "format_repaired": False,
                "comparison_used": False, "comparison_overrode": False,
                "string_agree": None, "model_agree": None}

        def finish(code, verdict=Verdict.UNKNOWN):
            return verdict, {**meta, "reason_codes": [code]}

        def agree():
            if self.require_quotes and meta["quote_missing"]:
                return finish("quote_not_found")
            return finish("derivation_agrees", Verdict.TRUE)

        def request(prompt, payload, *, structured_output=False):
            meta["model_calls"] += 1
            self.model_calls += 1
            options = {**self.config.judge["completion_options"], "temperature": 0}
            if structured_output:
                options["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "derivation", "schema": DERIVATION_SCHEMA},
                }
            return self.client.complete([
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                **options)

        if not evidences:
            return finish("no_evidence")
        if not question.strip() or not answer.strip():
            return finish("not_a_claim")
        # Deliberately no candidate answer or generated statement in this request.
        payload = {"question": question, "passages": [
            {"number": i, "text": evidence.text} for i, evidence in enumerate(evidences, 1)]}
        try:
            raw = request(self.prompt, payload, structured_output=self.structured_output)
        except Exception:
            return finish("judge_request_error")
        try:
            value, scores = _parse_derivation(raw, meta=meta)
        except (ValueError, TypeError, RecursionError, OverflowError):
            return finish("judge_format_error")
        meta.update(step_count=len(value["steps"]), quote_count=len(value["steps"]),
                    comparison_used=value["comparison"] is not None)
        for step in value["steps"]:
            number = step["passage"]
            if (not 1 <= number <= len(evidences)
                    or not _quote_found(step["quote"], evidences[number - 1].text)):
                meta["quote_missing"] += 1
        derived = value["final_answer"]
        if value["comparison"] is not None:
            best = (max if value["comparison"]["operator"] == "max" else min)(scores)
            winners = [item["name"] for item, score in zip(value["comparison"]["items"], scores)
                       if score == best]
            if len(winners) != 1:
                return finish("comparison_tie")
            derived = winners[0]
            meta["comparison_overrode"] = (value["final_answer"] is None or
                                           not _answers_agree(derived, value["final_answer"]))
        if derived is None:
            return finish("derivation_no_answer")
        meta["string_agree"] = _answers_agree(derived, answer)
        if meta["string_agree"]:
            return agree()
        if not self.equivalence:
            return finish("derivation_mismatch")
        try:
            raw = request(self.equivalence_prompt, {
                "question": question, "answer_a": derived, "answer_b": answer})
        except Exception:
            return finish("judge_request_error")
        try:
            value = extract_json_object(raw)
            if set(value) != {"same"} or type(value["same"]) is not bool:
                raise ValueError("Invalid answer equivalence")
        except (ValueError, TypeError, RecursionError):
            return finish("judge_format_error")
        meta["model_agree"] = value["same"]
        return agree() if value["same"] else finish("derivation_mismatch")

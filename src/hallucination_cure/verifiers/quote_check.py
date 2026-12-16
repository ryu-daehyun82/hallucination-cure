"""Quote membership and literal numeric values gate optional model judgments."""
import json
import re
import unicodedata
from dataclasses import replace

from ..config import CureConfig
from ..types import ClaimResult, Verdict
from .llm_judge import LLMJudgeVerifier
from ..json_output import extract_json_object


def normalize_quote(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


# Token extraction only: no inference about dates, units or numerical meaning.
_NUMBER = re.compile(r"(?<![0-9])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?%?(?![0-9])")


def numeric_tokens(text):
    return tuple(_NUMBER.findall(normalize_quote(text)))


class QuoteCheckJudgeVerifier(LLMJudgeVerifier):
    """Explicit optional quote judge."""

    def __init__(self, client, languages=None, config=None, reranker=None):
        config = config or CureConfig()
        if config.judge_mode != "quote":
            config = replace(config, judge_mode="quote")
        super().__init__(client, languages, config, reranker)

    def verify(self, claim, sources):
        reasons = []
        evidence = None
        calls_before = self.model_calls

        def finish(verdict, code, correction=None):
            self.reason_counts[code] += 1
            return ClaimResult(
                claim, verdict,
                self.config.thresholds["judge_confidence"] if verdict is not Verdict.UNKNOWN else 0.0,
                evidence, correction, self.name,
                [*reasons, code, "model_calls:" + str(self.model_calls - calls_before)])

        def unknown(code):
            return finish(Verdict.UNKNOWN, code)

        pack = self.languages.get(claim.lang)
        if pack is None:
            return unknown("unsupported_language:" + claim.lang)
        if claim.modality != "assert" or pack.analyze(claim.text).modality != "assert":
            return unknown("not_a_claim")
        values = numeric_tokens(claim.text)
        k = self.config.retrieval["k"]
        candidates, seen, origins = [], {}, {}
        try:
            for source in sources:
                for candidate in source.search(claim, k):
                    if candidate.meta.get("lang", claim.lang) != claim.lang:
                        continue
                    if candidate.id in seen:
                        if seen[candidate.id] != candidate:
                            return unknown("ambiguous_evidence_id")
                        continue
                    seen[candidate.id] = candidate
                    origins[candidate.id] = source
                    candidates.append(candidate)
            if not candidates:
                return unknown("no_candidates")
            if self.reranker:
                candidates = self.reranker.rerank(claim, candidates)
            candidates = candidates[:k]
            payload = {"claim": claim.text, "evidence": [
                {"number": i, "text": item.text} for i, item in enumerate(candidates, 1)]}
            self.model_calls += 1
            raw = self.client.complete([
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                **self.config.judge["completion_options"])
        except Exception as exc:
            reasons.append("judge_error:" + type(exc).__name__)
            return unknown("judge_request_error")
        reasons.append("judge_raw:" + str(raw))
        try:
            response = extract_json_object(raw)
        except (ValueError, TypeError):
            return unknown("judge_format_error")
        if (not isinstance(response, dict) or set(response) - {"label", "evidence_id", "quote"}
                or not isinstance(response.get("label"), str)
                or response["label"] not in {"SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"}):
            return unknown("judge_format_error")
        label = response["label"]
        if label == "NOT_ENOUGH_INFO":
            return unknown("no_evidence")
        quote = response.get("quote")
        if not isinstance(quote, str) or not normalize_quote(quote):
            return unknown("quote_not_found")
        normalized = normalize_quote(quote)
        number = response.get("evidence_id")
        # An absent/invalid number falls back to the supplied candidates only.
        selected = ([candidates[number - 1]] if type(number) is int and 1 <= number <= len(candidates)
                    else candidates)
        matches = [item for item in selected if normalized in normalize_quote(item.text)]
        if not matches:
            return unknown("quote_not_found")
        if len(normalized) < self.config.quote_min_chars:
            return unknown("quote_too_short")
        evidence = matches[0]
        reasons.extend(["quote:" + evidence.id, "quote_raw:" + quote])
        if label == "SUPPORTED" and not set(values).issubset(numeric_tokens(quote)):
            return unknown("value_not_in_quote")
        if label == "REFUTED" and self.config.refute_confirm:
            payload = {"claim": claim.text, "quote": quote}
            try:
                self.model_calls += 1
                raw = self.client.complete([
                    {"role": "system", "content": self.confirm_prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    **self.config.judge["completion_options"])
            except Exception as exc:
                reasons.append("confirm_error:" + type(exc).__name__)
                return unknown("refute_not_confirmed")
            reasons.append("confirm_raw:" + str(raw))
            try:
                confirmation = extract_json_object(raw)
            except (ValueError, TypeError):
                reasons.append("refute_confirm_format_error")
                return unknown("refute_not_confirmed")
            if (not isinstance(confirmation, dict) or set(confirmation) != {"contradicts"}
                    or type(confirmation["contradicts"]) is not bool):
                reasons.append("refute_confirm_format_error")
                return unknown("refute_not_confirmed")
            if not confirmation["contradicts"]:
                return unknown("refute_not_confirmed")
            reasons.append("confirmed_relationship")
        if label == "REFUTED" and not evidence.truth:
            return unknown("refuted_false_evidence_is_not_proof")
        verdict = Verdict.TRUE if evidence.truth and label == "SUPPORTED" else Verdict.FALSE
        correction = None
        if verdict is Verdict.FALSE:
            if evidence.truth:
                correction = evidence.text
            elif evidence.contradicts:
                correction = self._find_correction(origins[evidence.id], evidence, claim.lang)
        return finish(verdict, "candidate_bound_judgment", correction)

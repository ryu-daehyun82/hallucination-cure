"""Local benchmark bookkeeping around the repository's public LLM interfaces.

Never retain exception messages, prompts, or raw model responses in result records.
"""

from collections import Counter
import ipaddress
import json
import math
import os
from pathlib import Path
import re
from urllib.error import URLError
from urllib.parse import urlsplit

from hallucination_cure import CureConfig, OpenAICompatClient

LLM_METHODS = {"cure-llm", "llm-raw"}
GUARD_CODES = {"non_assertion", "compound_claim", "scope_marker", "term_mismatch",
               "double_transformation", "polarity_conflict"}
CONFIRM_CODES = {"confirm_subject_mismatch", "confirm_property_mismatch",
                 "confirm_relation_mismatch"}
FORMAT_CODES = {"invalid_judge_schema", "invalid_judge_verdict", "invalid_evidence_id",
                "invalid_confirm_schema", "judge_format_error", "refute_confirm_format_error"}
QUOTE_CODES = {"not_a_claim", "no_evidence", "quote_not_found", "quote_too_short",
               "value_not_in_quote", "refute_not_confirmed", "judge_format_error",
               "judge_request_error", "no_candidates", "ambiguous_evidence_id",
               "refuted_false_evidence_is_not_proof", "candidate_bound_judgment"}
REASON_CODES = GUARD_CODES | CONFIRM_CODES | FORMAT_CODES | QUOTE_CODES | {
    "judges_disagree", "judge_abstained", "consensus_agreed",
    "not_enough_info", "confirmed_relationship", "judge_confirm_disabled",
    "exact_structure", "polarity_parity", "no_structural_match", "conflicting_evidence",
    "unsupported_language"}
ERROR_CODES = {"timeout", "format_error", "request_error"}
RAW_LABELS = {"SUPPORTED": "TRUE", "REFUTED": "FALSE", "NOT_ENOUGH_INFO": "UNKNOWN"}


def endpoint_is_local(base_url):
    """Classify loopback hosts without resolving DNS or retaining the address."""
    try:
        parsed = urlsplit(base_url)
        host = parsed.hostname
        port = parsed.port
        if (parsed.scheme not in {"http", "https"} or not host
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment or any(c.isspace() for c in base_url)
                or (port is not None and port == 0)):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError("llm-base-url must be an HTTP(S) URL without credentials, query or fragment") from None
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or bool(getattr(address, "ipv4_mapped", None)
                                       and address.ipv4_mapped.is_loopback)


def validate_llm_options(base_url, model, timeout):
    endpoint_is_local(base_url)
    if (not isinstance(model, str) or not model.strip() or "://" in model
            or model.startswith(("/", "\\", "~")) or "/Users/" in model or "/home/" in model
            or any(ord(c) < 32 for c in model)):
        raise ValueError("llm-model must be a nonempty model identifier, not a URL or absolute path")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("llm-timeout must be finite and positive")


def create_llm_client(base_url, model, timeout=60):
    validate_llm_options(base_url, model, timeout)
    # Use the repository's environment loader for the key only. Explicit CLI options
    # control endpoint/model/timeout, and unrelated environment settings stay disabled.
    env = {key: os.environ[key] for key in ("HCURE_LLM_API_KEY",) if key in os.environ}
    return OpenAICompatClient(base_url=base_url, model=model, timeout=timeout,
                              config=CureConfig.from_env(environ=env))


def llm_run_name(method, model, judge_guard="strict", judge_confirm=True,
                 judge_mode="consensus", refute_confirm=True):
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model).strip("._-") or "model"
    name = f"{method}_{safe_model}"
    if method == "cure-llm":
        if judge_mode == "consensus":
            name += "_consensus"
        elif judge_mode == "quote":
            name += f"_quote_refconf-{'on' if refute_confirm else 'off'}"
        else:
            name += f"_guard-{judge_guard}_confirm-{'on' if judge_confirm else 'off'}"
    return name


def _exception_code(exc):
    if isinstance(exc, URLError) and isinstance(exc.reason, BaseException):
        return _exception_code(exc.reason)
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, (ValueError, KeyError, IndexError, TypeError)):
        return "format_error"
    return "request_error"


class CountedClient:
    """Count attempted completions (including failures); keep only safe error codes."""

    def __init__(self, client):
        self.client = client
        self.model_calls = 0
        self.failures = Counter()

    def complete(self, messages, **opts):
        self.model_calls += 1
        try:
            raw = self.client.complete(messages, **opts)
            if not isinstance(raw, str):
                raise TypeError("LLM completion must be text")
            return raw
        except Exception as exc:
            self.failures[(type(exc).__name__, _exception_code(exc))] += 1
            raise

    def error_counts(self):
        errors = Counter()
        for (_, code), count in self.failures.items():
            errors[code] += count
        return errors


def cure_diagnostics(report, judge, client):
    """Export only known codes; raw reasons and exception details never leave here."""
    guards = Counter({code: count for code, count in judge.guard_counts.items()
                      if code in GUARD_CODES})
    errors = client.error_counts()
    transport_failures = Counter()
    reason_codes = []
    for (exception_type, _), count in client.failures.items():
        transport_failures[exception_type] += count
    for result in report.claims:
        for reason in result.reasons:
            code, _, detail = reason.partition(":")
            if reason in REASON_CODES:
                reason_codes.append(reason)
            elif code in {"non_assertion", "unsupported_language"}:
                reason_codes.append(code)
            if code in CONFIRM_CODES:
                guards[code] += 1
            elif code in FORMAT_CODES:
                errors["format_error"] += 1
            elif code in {"judge_error", "confirm_error"}:
                # Calls already counted at the transport boundary must not be doubled.
                if transport_failures[detail]:
                    transport_failures[detail] -= 1
                else:
                    errors["format_error" if detail in {
                        "JSONDecodeError", "ValueError", "TypeError", "KeyError", "IndexError"
                    } else "timeout" if detail == "TimeoutError" else "request_error"] += 1
    return {"model_calls": judge.model_calls, "guard_reasons": sorted(guards.elements()),
            "reason_codes": reason_codes,
            "model_error": bool(errors), "model_error_counts": dict(sorted(errors.items()))}


def decided_by(claims, actual):
    if actual == "UNKNOWN":
        return "none"
    # FALSE requires only one false claim; attribute it to the first such verifier.
    if actual == "FALSE":
        return next(result.verifier for result in claims if result.verdict.value == "FALSE")
    # TRUE requires every claim; the judge is essential if it decided any of them.
    return "llm_judge" if any(result.verifier == "llm_judge" for result in claims) else "structural"


def load_raw_prompt():
    return (Path(__file__).parent / "prompts/raw_judge.txt").read_text(encoding="utf-8")


def raw_judge(item, client, prompt):
    errors = Counter()
    actual = "UNKNOWN"
    try:
        raw = client.complete([
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(
                {"claim": item["claim"], "evidence": item["evidence"]}, ensure_ascii=False)}],
            temperature=0)
    except Exception:
        errors.update(client.error_counts())
    else:
        label = raw.strip()
        if label in RAW_LABELS:
            actual = RAW_LABELS[label]
        else:
            errors["format_error"] += 1
    return actual, {"model_calls": client.model_calls, "guard_reasons": [], "reason_codes": [],
                    "model_error": bool(errors), "model_error_counts": dict(errors),
                    "decided_by": "llm_raw" if actual != "UNKNOWN" else "none"}

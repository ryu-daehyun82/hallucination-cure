"""No server: exercise quote gates, legacy selection and public result contracts."""
import json

import pytest

from hallucination_cure import (Claim, CureConfig, Evidence, LLMJudgeVerifier,
                               QuoteCheckJudgeVerifier, Verdict, get_verifier)
from eval.external.cure_source import MemoryEvidenceSource, make_llm_cure
from eval.external import llm_methods, run_external
from hallucination_cure.verifiers.quote_check import numeric_tokens


class FakeLLM:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def complete(self, messages, **opts):
        self.calls.append((messages, opts))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def response(label="SUPPORTED", evidence_id=1, quote="Fire is hot."):
    return json.dumps({"label": label, "evidence_id": evidence_id, "quote": quote})


def check(first=None, second=None, *, claim="Fire feels warm", evidence=None, lang="en", **settings):
    fake = FakeLLM(first if first is not None else response(), second)
    config = CureConfig(judge_mode="quote", **settings)
    judge = LLMJudgeVerifier(fake, config=config)
    source = MemoryEvidenceSource(evidence if evidence is not None else ["Fire is hot."], lang)
    result = judge.verify(Claim(claim, lang), [source])
    return result, judge, fake


@pytest.mark.parametrize("lang,claim,text", [
    ("en", "The whole exceeds the part", "Part is smaller than whole."),
    ("ko", "학생 수는 120명이다", "이 학교의 학생은 120명이다."),
])
def test_default_supported_quote_ignores_legacy_guards(lang, claim, text):
    result, judge, fake = check(response(quote=text), claim=claim, evidence=[text], lang=lang)
    assert result.verdict is Verdict.TRUE and result.confidence == 1
    assert judge.config.judge_mode == "quote" and judge.config.judge_guard == "strict"
    assert judge.model_calls == len(fake.calls) == 1
    assert not judge.guard_counts and judge.reason_counts == {"candidate_bound_judgment": 1}
    assert "quote:sentence:0" in result.reasons and "quote_raw:" + text in result.reasons
    assert result.reasons[-1] == "model_calls:1" and result.correction is None
    assert json.loads(fake.calls[0][0][1]["content"])["evidence"] == [{"number": 1, "text": text}]


@pytest.mark.parametrize("quote,evidence", [
    ("FIRE   is\n HOT.", "Fire is hot."),
    ("fire is hot.", "Ｆｉｒｅ　ｉｓ　ｈｏｔ．"),
    ("학생은 120명이다", "전체 학생은   120명이다."),
])
def test_quote_nfkc_casefold_whitespace(quote, evidence):
    result, _, _ = check(response(quote=quote), evidence=[evidence])
    assert result.is_true()


@pytest.mark.parametrize("quote,code", [
    ("Fire is freezing.", "quote_not_found"), (None, "quote_not_found"),
    ("", "quote_not_found"), ([], "quote_not_found"),
    ("is hot", "quote_too_short"), ("warm", "quote_not_found"),
])
def test_quote_membership_and_minimum(quote, code):
    result, judge, fake = check(response(quote=quote))
    assert result.is_unknown() and result.confidence == 0 and result.correction is None
    assert code in result.reasons and judge.model_calls == len(fake.calls) == 1


def test_minimum_is_configurable_and_normalized():
    assert check(response(quote="is hot"), quote_min_chars=6)[0].is_true()
    result = check(response(quote="IS   HOT"), quote_min_chars=7)[0]
    assert "quote_too_short" in result.reasons
    assert check(quote_min_chars=12)[0].is_true()
    assert "quote_too_short" in check(quote_min_chars=13)[0].reasons


@pytest.mark.parametrize("identifier", [None, 0, 99, "1", False, [], {}])
def test_invalid_or_absent_evidence_number_searches_supplied_sentences(identifier):
    result, _, _ = check(response(evidence_id=identifier), evidence=["Ice is cold.", "Fire is hot."])
    assert result.is_true() and result.evidence.id == "sentence:1"


def test_valid_number_is_binding_and_missing_number_falls_back():
    result, _, _ = check(response(evidence_id=1), evidence=["Ice is cold.", "Fire is hot."])
    assert "quote_not_found" in result.reasons
    result, _, _ = check('{"label":"SUPPORTED","quote":"Fire is hot."}')
    assert result.is_true()


@pytest.mark.parametrize("claim,quote", [
    ("The building opened in 1999", "The building opened in 1998."),
    ("There are 1,200 members", "There are 120 members."),
    ("The share is 12.5%", "The share is 12.6%."),
    ("The day is 2020-01-02", "The day is 2020-01-03."),
    ("The value is 19", "The value is 2019."),
    ("학생 수는 120명이다", "학생 수는 121명이다."),
])
def test_supported_numeric_tokens_must_be_in_quote(claim, quote):
    result, _, fake = check(response(quote=quote), claim=claim, evidence=[quote])
    assert result.is_unknown() and "value_not_in_quote" in result.reasons
    assert len(fake.calls) == 1


def test_numbers_elsewhere_in_sentence_do_not_rescue_quote():
    text = "Fire is hot. In 1999 there was a fire."
    result, _, _ = check(claim="Fire warmed the room in 1999", evidence=[text])
    assert "value_not_in_quote" in result.reasons


def test_numeric_tokens_are_literal_language_neutral_values():
    assert numeric_tokens("1999년 12.5% 1,234 2020-01-02 Ｏ １２") == (
        "1999", "12.5%", "1,234", "2020", "01", "02", "12")
    text = "In 1999, the share was 12.5% for 1,200 people."
    assert check(response(quote=text), claim=text, evidence=[text])[0].is_true()


@pytest.mark.parametrize("lang,claim,text", [
    ("en", "The tower opened in 1999", "The tower opened in 2001."),
    ("ko", "학생 수는 120명이다", "학생 수는 121명이다."),
])
def test_refuted_confirms_incompatibility_only(lang, claim, text):
    result, judge, fake = check(response("REFUTED", quote=text), '{"contradicts":true}',
                                claim=claim, evidence=[text], lang=lang)
    assert result.is_false() and result.correction == text and result.confidence == 1
    assert judge.model_calls == len(fake.calls) == 2
    assert json.loads(fake.calls[1][0][1]["content"]) == {"claim": claim, "quote": text}
    assert "confirm_raw:{\"contradicts\":true}" in result.reasons
    assert result.reasons[-1] == "model_calls:2"


@pytest.mark.parametrize("confirmation", [
    '{"contradicts":false}', "not json", "[]", "null", "{}", '{"contradicts":1}',
    '{"contradicts":"true"}', '{"contradicts":true,"extra":1}',
    '{"contradicts":false,"contradicts":true}', TimeoutError("private failure"),
])
def test_refute_false_or_malformed_confirmation_abstains(confirmation):
    result, judge, _ = check(response("REFUTED"), confirmation)
    assert result.is_unknown() and "refute_not_confirmed" in result.reasons
    assert result.confidence == 0 and result.correction is None and judge.model_calls == 2


def test_refute_confirmation_off_and_supported_always_use_one_call():
    for label in ("SUPPORTED", "REFUTED"):
        result, judge, fake = check(response(label), refute_confirm=False)
        assert result.verdict is (Verdict.TRUE if label == "SUPPORTED" else Verdict.FALSE)
        assert judge.model_calls == len(fake.calls) == 1


def test_refute_quote_must_pass_before_confirmation():
    result, judge, _ = check(response("REFUTED", quote="Fire is freezing."))
    assert "quote_not_found" in result.reasons and judge.model_calls == 1


@pytest.mark.parametrize("raw", [
    "not json", "```json\n{}\n```", "[]", "null", '"SUPPORTED"', '{}',
    '{"label":"TRUE"}', '{"label":[]}', '{"label":"SUPPORTED","extra":1}',
    '{"label":"SUPPORTED","label":"REFUTED","quote":"Fire is hot."}',
])
def test_invalid_judge_format(raw):
    result, judge, _ = check(raw)
    assert result.is_unknown() and "judge_format_error" in result.reasons
    assert judge.model_calls == 1


def test_missing_quote_and_nei():
    assert "quote_not_found" in check('{"label":"SUPPORTED"}')[0].reasons
    result, judge, _ = check(response("NOT_ENOUGH_INFO", None, None))
    assert result.is_unknown() and "no_evidence" in result.reasons and judge.model_calls == 1


@pytest.mark.parametrize("text,lang", [
    ("Fire is hot?", "en"), ("If fire is hot", "en"),
    ("불은 뜨겁다?", "ko"), ("불이 뜨겁다면", "ko"),
])
def test_nonassertion_skips_model(text, lang):
    result, judge, fake = check(claim=text, lang=lang)
    assert result.is_unknown() and "not_a_claim" in result.reasons
    assert judge.model_calls == 0 and not fake.calls


def test_no_candidates_and_unsupported_language():
    assert "no_candidates" in check(evidence=[])[0].reasons
    assert "unsupported_language:fr" in check(lang="fr")[0].reasons


@pytest.mark.parametrize("label,truth,expected", [
    ("SUPPORTED", True, Verdict.TRUE), ("REFUTED", True, Verdict.FALSE),
    ("SUPPORTED", False, Verdict.FALSE), ("REFUTED", False, Verdict.UNKNOWN),
])
def test_registered_truth_and_direct_correction_contract(label, truth, expected):
    source = MemoryEvidenceSource([], "en")
    source.evidence = (
        Evidence("negative", "Fire is cold.", source.name, truth, "positive", {"lang": "en"}),
        Evidence("positive", "Fire is hot.", source.name, True, meta={"lang": "en"}))
    fake = FakeLLM(response(label, 1, "Fire is cold."), '{"contradicts":true}')
    judge = QuoteCheckJudgeVerifier(fake)
    result = judge.verify(Claim("Fire feels warm", "en"), [source])
    assert result.verdict is expected
    assert result.correction == ("Fire is cold." if truth and label == "REFUTED" else
                                  "Fire is hot." if not truth and label == "SUPPORTED" else None)
    if not truth and label == "REFUTED":
        assert "refuted_false_evidence_is_not_proof" in result.reasons


def test_correction_lookup_is_source_and_language_bound():
    source = MemoryEvidenceSource([], "en")
    source.evidence = (Evidence("negative", "Fire is cold.", source.name, False,
                                "positive", {"lang": "en"}),
                       Evidence("positive", "불은 뜨겁다", source.name, meta={"lang": "ko"}))
    other = MemoryEvidenceSource(["Fire is hot."], "en")
    other.evidence = (Evidence("positive", "Fire is hot.", "other", meta={"lang": "en"}),)
    judge = QuoteCheckJudgeVerifier(FakeLLM(response(quote="Fire is cold.")))
    result = judge.verify(Claim("Fire feels warm", "en"), [source, other])
    assert result.is_false() and result.correction is None


def test_named_quote_class_and_registry_and_legacy_mode():
    assert get_verifier("quote_check") is QuoteCheckJudgeVerifier
    assert QuoteCheckJudgeVerifier(None).config.judge_mode == "quote"
    fake = FakeLLM('{"verdict":"SUPPORTED","evidence_id":"sentence:0"}')
    judge = LLMJudgeVerifier(fake, config=CureConfig(judge_mode="legacy", judge_guard="off",
                                                   judge_confirm=False))
    assert judge.verify(Claim("Fire feels warm", "en"), [MemoryEvidenceSource(["Fire is hot."], "en")]).is_true()
    assert judge.model_calls == 1 and "same_subject" in judge.confirm_prompt


@pytest.mark.parametrize("settings", [
    {"judge_mode": "bad"}, {"judge_mode": []}, {"refute_confirm": "true"},
    {"quote_min_chars": True}, {"quote_min_chars": 0}, {"quote_min_chars": -1},
    {"quote_min_chars": 8.5},
])
def test_new_config_validation(settings):
    with pytest.raises(ValueError):
        CureConfig(**settings)


def test_new_config_file_and_env_override(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"judge_mode": "legacy", "quote_min_chars": 20, "refute_confirm": False}))
    config = CureConfig.from_file(path, environ={"HCURE_JUDGE_MODE": "quote", "HCURE_QUOTE_MIN_CHARS": "9",
                                               "HCURE_REFUTE_CONFIRM": "on"})
    assert (config.judge_mode, config.quote_min_chars, config.refute_confirm) == ("quote", 9, True)
    assert CureConfig.from_env({"HCURE_REFUTE_CONFIRM": "false"}).refute_confirm is False
    with pytest.raises(ValueError):
        CureConfig.from_env({"HCURE_REFUTE_CONFIRM": "yes"})


def test_cure_quote_default_structural_first_and_calls_across_claims():
    item = {"id": "one", "lang": "en", "claim": "Fire is hot. Water feels warm.",
            "evidence": ["Fire is hot.", "Water is warm."], "expect": "TRUE"}
    fake = FakeLLM(response(evidence_id=2, quote="Water is warm."))
    cure, structural, judge = make_llm_cure(item, fake, judge_mode="quote")
    assert cure.config is structural.config is judge.config and cure.config.judge_mode == "quote"
    report = cure.check(item["claim"], "en")
    assert [result.verifier for result in report.claims] == ["structural", "llm_judge"]
    assert all(result.is_true() for result in report.claims) and judge.model_calls == 1
    judge.client = FakeLLM(response(quote="Fire is hot."))
    judge.verify(Claim("Fire feels warm", "en"), cure.sources)
    assert judge.model_calls == 2


@pytest.mark.parametrize("refconf", [True, False])
def test_external_quote_diagnostics_and_filename(refconf):
    item = {"id": "one", "lang": "en", "claim": "The tower opened in 1999",
            "evidence": ["The tower opened in 2001."], "expect": "FALSE"}
    fake = FakeLLM(response("REFUTED", quote=item["evidence"][0]), '{"contradicts":true}')
    rows = run_external.evaluate_rows([item], method="cure-llm", judge_mode="quote", llm_client=fake, refute_confirm=refconf)
    assert rows[0]["actual"] == "FALSE" and rows[0]["model_calls"] == (2 if refconf else 1)
    assert rows[0]["reason_codes"][-1] == "candidate_bound_judgment"
    result = run_external.build_result(rows, method="cure-llm", judge_mode="quote", dataset="fever", split="valid",
        sample_file="sample.json", sample={"n": 1, "seed": 13, "source_count": 1, "source_files": []},
        llm_model="gemma3:12b", llm_local=True, refute_confirm=refconf)
    run_external.validate_result(result)
    serialized = json.dumps(result)
    for private in (item["claim"], item["evidence"][0], "judge_raw:", "quote_raw:", "confirm_raw:"):
        assert private not in serialized
    meta = result["meta"]
    assert meta["judge_mode"] == "quote" and meta["refute_confirm"] is refconf
    assert meta["judge_guard"] is meta["judge_confirm"] is None
    assert meta["reason_counts"]["candidate_bound_judgment"] == 1
    assert meta["name"] == f"cure-llm_gemma3_12b_quote_refconf-{'on' if refconf else 'off'}"


@pytest.mark.parametrize("raw,confirmation,code,error", [
    (response(quote="Fire is freezing."), None, "quote_not_found", {}),
    (response("NOT_ENOUGH_INFO", None, None), None, "no_evidence", {}),
    ("PRIVATE malformed", None, "judge_format_error", {"format_error": 1}),
    (response("REFUTED"), '{"contradicts":false}', "refute_not_confirmed", {}),
    (response("REFUTED"), '{}', "refute_not_confirmed", {"format_error": 1}),
    (response("REFUTED"), TimeoutError("PRIVATE endpoint"), "refute_not_confirmed", {"timeout": 1}),
    (TimeoutError("PRIVATE endpoint"), None, "judge_request_error", {"timeout": 1}),
])
def test_external_safe_codes_and_model_errors(raw, confirmation, code, error):
    item = {"id": "one", "lang": "en", "claim": "Fire feels warm",
            "evidence": ["Fire is hot."], "expect": "TRUE"}
    rows = run_external.evaluate_rows([item], method="cure-llm", judge_mode="quote", llm_client=FakeLLM(raw, confirmation))
    assert rows[0]["actual"] == "UNKNOWN" and code in rows[0]["reason_codes"]
    assert rows[0]["model_error_counts"] == error
    assert "PRIVATE" not in json.dumps(rows)


def test_quote_result_writer_rejects_injected_reason_codes(tmp_path):
    with pytest.raises(ValueError):
        run_external.write_result({"rows": [{"reason_codes": ["quote_raw:PRIVATE"]}]}, tmp_path / "out.json")


@pytest.mark.parametrize("payload", [
    {"rows": [], "meta": {"reason_counts": {"quote_raw:PRIVATE": 1}}},
    {"rows": [{"scores": {"quote": "PRIVATE"}}]},
    {"rows": [{"scores": {"quote_raw": "PRIVATE"}}]},
])
def test_quote_result_writer_rejects_nested_quotes_and_meta_codes(tmp_path, payload):
    with pytest.raises(ValueError):
        run_external.write_result(payload, tmp_path / "out.json")


def test_quote_confidence_uses_existing_threshold_config():
    result, _, _ = check(thresholds={"judge_confidence": 0.73})
    assert result.is_true() and result.confidence == 0.73
    result, _, _ = check(response(quote="is hot"), thresholds={"judge_confidence": 0.73})
    assert result.is_unknown() and result.confidence == 0


@pytest.mark.parametrize("claim,lang,text", [
    ("Fire is hot and ice is hot", "en", "Fire is hot."),
    ("불만 뜨겁다", "ko", "이 문장의 근거는 불은 뜨겁다."),
])
def test_quote_does_not_run_legacy_compound_or_scope_guards(claim, lang, text):
    result, judge, _ = check(response(quote=text), claim=claim, lang=lang, evidence=[text])
    assert result.is_true() and not judge.guard_counts and judge.model_calls == 1


def test_external_structural_decisions_also_export_safe_reason_codes():
    item = {"id": "one", "lang": "en", "claim": "Fire is hot.",
            "evidence": ["Fire is hot."], "expect": "TRUE"}
    row = run_external.evaluate_rows([item], method="cure-llm", judge_mode="quote", llm_client=FakeLLM())[0]
    assert row["model_calls"] == 0 and row["actual"] == "TRUE"
    assert row["reason_codes"] == ["exact_structure", "polarity_parity"]

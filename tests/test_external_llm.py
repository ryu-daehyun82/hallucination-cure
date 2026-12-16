import json
from pathlib import Path
from urllib.error import URLError

import pytest

from hallucination_cure import LLMJudgeVerifier, OpenAICompatClient, StructuralVerifier
from eval.external import llm_methods, run_external, sample
from eval.external.cure_source import make_llm_cure


def judgment(label="SUPPORTED", evidence_id="sentence:0"):
    return json.dumps({"verdict": label, "evidence_id": evidence_id})


def confirmation(**changes):
    return json.dumps({"same_subject": True, "same_property": True,
                       "relation": "EQUIVALENT", **changes})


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


def item(identifier="one", **changes):
    return {"id": identifier, "lang": "en", "claim": "Water is hot.",
            "evidence": ["Fire is hot."], "expect": "TRUE", **changes}


def result_for(rows, method="cure-llm", **opts):
    return run_external.build_result(
        rows, method=method, judge_mode="legacy", dataset="fever", split="valid", sample_file="sample.json",
        sample={"n": len(rows), "seed": 13, "source_count": len(rows), "source_files": []},
        llm_model="org/model:tiny", llm_local=True, **opts)


@pytest.mark.parametrize("guard", ["strict", "off"])
@pytest.mark.parametrize("confirm", [True, False])
def test_llm_config_chain_and_behavior(guard, confirm):
    fake = FakeLLM(judgment(), confirmation())
    cure, structural, judge = make_llm_cure(item(), fake, judge_mode="legacy", judge_guard=guard,
                                           judge_confirm=confirm)
    assert cure.config.judge_guard == judge.config.judge_guard == guard
    assert cure.config.judge_confirm is judge.config.judge_confirm is confirm
    assert cure.config is structural.config is judge.config
    assert cure.verifier.verifiers == (structural, judge)
    assert isinstance(structural, StructuralVerifier) and isinstance(judge, LLMJudgeVerifier)
    assert [entry.text for entry in cure.sources[0].entries()] == item()["evidence"]
    assert cure.config.embedding_model is None

    rows = run_external.evaluate_rows([item()], method="cure-llm", judge_mode="legacy", llm_client=fake,
                                      judge_guard=guard, judge_confirm=confirm)
    row = rows[0]
    assert row["actual"] == ("UNKNOWN" if guard == "strict" else "TRUE")
    assert row["decided_by"] == ("none" if guard == "strict" else "llm_judge")
    assert row["guard_reasons"] == (["term_mismatch"] if guard == "strict" else [])
    assert row["model_calls"] == len(fake.calls) == (2 if confirm else 1)
    assert not row["model_error"]
    assert 0 <= row["index_seconds"] <= row["check_seconds"] <= row["elapsed_seconds"]
    meta = result_for(rows, judge_guard=guard, judge_confirm=confirm)["meta"]
    assert meta["judge_guard"] == guard and meta["judge_confirm"] is confirm
    assert meta["model_calls"] == row["model_calls"]
    assert meta["guard_reason_counts"] == ({"term_mismatch": 1} if guard == "strict" else {})
    assert meta["decisions_by_verifier"] == {
        "structural": 0, "llm_judge": int(guard == "off"), "none": int(guard == "strict")}


def test_llm_default_strict_confirmation_and_successful_judge_decision():
    fake = FakeLLM(judgment("REFUTED"), confirmation(relation="CONTRADICTS"))
    row = run_external.evaluate_rows([
        item(claim="Whole is smaller than part", evidence=["Part is smaller than whole"])
    ], method="cure-llm", judge_mode="legacy", llm_client=fake)[0]
    assert row["actual"] == "FALSE" and row["decided_by"] == "llm_judge"
    assert row["model_calls"] == 2 and not row["guard_reasons"] and not row["model_error"]


def test_llm_structural_short_circuit_and_item_evidence_isolation():
    fake = FakeLLM(judgment("NOT_ENOUGH_INFO"))
    rows = run_external.evaluate_rows([
        item("one", claim="Fire is hot."),
        item("two", evidence=[]),
        item("three", evidence=["Ice is hot."]),
    ], method="cure-llm", judge_mode="legacy", llm_client=fake)
    assert [row["actual"] for row in rows] == ["TRUE", "UNKNOWN", "UNKNOWN"]
    assert [row["decided_by"] for row in rows] == ["structural", "none", "none"]
    assert [row["model_calls"] for row in rows] == [0, 0, 1]
    assert json.loads(fake.calls[0][0][1]["content"])["evidence"] == [
        {"number": 1, "evidence_id": "sentence:0", "text": "Ice is hot."}]
    assert result_for(rows)["meta"]["decisions_by_verifier"] == {
        "structural": 1, "llm_judge": 0, "none": 2}


@pytest.mark.parametrize("text,lang,evidence,code", [
    ("Fire is hot and ice is hot", "en", "Fire is hot", "compound_claim"),
    ("불만 뜨겁다", "ko", "불은 뜨겁다", "scope_marker"),
    ("He said fire is cold", "en", "Fire is cold", "non_assertion"),
])
def test_llm_precall_guard_counts(text, lang, evidence, code):
    fake = FakeLLM()
    row = run_external.evaluate_rows([item(claim=text, lang=lang, evidence=[evidence])],
                                      method="cure-llm", judge_mode="legacy", llm_client=fake)[0]
    assert row["actual"] == "UNKNOWN" and row["guard_reasons"] == [code]
    assert row["model_calls"] == 0 and not fake.calls and not row["model_error"]


@pytest.mark.parametrize("changes,code", [
    ({"same_subject": False}, "confirm_subject_mismatch"),
    ({"same_property": False}, "confirm_property_mismatch"),
    ({"relation": "DIFFERENT"}, "confirm_relation_mismatch"),
])
def test_llm_confirmation_holds_are_guard_codes_not_model_errors(changes, code):
    fake = FakeLLM(judgment(), confirmation(**changes))
    row = run_external.evaluate_rows([item()], method="cure-llm", judge_mode="legacy", llm_client=fake,
                                      judge_guard="off")[0]
    assert row["actual"] == "UNKNOWN" and row["guard_reasons"] == [code]
    assert not row["model_error"] and row["model_calls"] == 2
    assert result_for([row])["meta"]["guard_reason_counts"] == {code: 1}


@pytest.mark.parametrize("method", ["cure-llm", "llm-raw"])
@pytest.mark.parametrize("error,code", [
    (TimeoutError("private timeout details"), "timeout"),
    (URLError(TimeoutError("private URL")), "timeout"),
    (OSError("private endpoint"), "request_error"),
    (RuntimeError("private failure"), "request_error"),
    (KeyError("private response schema"), "format_error"),
    (None, "format_error"),
])
def test_llm_model_errors_abstain_and_continue_with_exact_counts(method, error, code):
    fake = (FakeLLM(error, judgment(), confirmation()) if method == "cure-llm"
            else FakeLLM(error, "SUPPORTED"))
    rows = run_external.evaluate_rows([item("broken"), item("next")], method=method, judge_mode="legacy",
                                      llm_client=fake, judge_guard="off")
    assert [row["actual"] for row in rows] == ["UNKNOWN", "TRUE"]
    assert rows[0]["model_error"] and rows[0]["decided_by"] == "none"
    assert rows[0]["model_error_counts"] == {code: 1}
    assert not rows[1]["model_error"]
    meta = result_for(rows, method)["meta"]
    assert meta["model_error"] == 1 and meta["model_error_counts"][code] == 1
    assert sum(meta["model_error_counts"].values()) == 1
    assert meta["model_calls"] == len(fake.calls) == (3 if method == "cure-llm" else 2)


@pytest.mark.parametrize("stage", ["judge", "confirm"])
@pytest.mark.parametrize("response", [
    "private malformed response", "[]", "null", "{}",
    '{"verdict":"SUPPORTED","verdict":"REFUTED","evidence_id":"sentence:0"}',
])
def test_llm_judge_and_confirmation_format_errors(stage, response):
    fake = FakeLLM(response) if stage == "judge" else FakeLLM(judgment(), response)
    row = run_external.evaluate_rows([item()], method="cure-llm", judge_mode="legacy", llm_client=fake,
                                      judge_guard="off")[0]
    assert row["actual"] == "UNKNOWN" and row["model_error"]
    assert row["model_error_counts"] == {"format_error": 1}
    assert row["model_calls"] == (1 if stage == "judge" else 2)


@pytest.mark.parametrize("response", [judgment("BAD"), judgment(evidence_id="missing")])
def test_llm_invalid_verdict_or_evidence_id_is_format_error(response):
    row = run_external.evaluate_rows([item()], method="cure-llm", judge_mode="legacy", llm_client=FakeLLM(response))[0]
    assert row["actual"] == "UNKNOWN" and row["model_error_counts"] == {"format_error": 1}


def test_llm_confirmation_timeout_and_item_wide_failure_override_structural_false():
    fake = FakeLLM(judgment(), TimeoutError("private confirmation"))
    row = run_external.evaluate_rows([
        item(claim="The sky is blue. Water is hot.",
             evidence=["The sky is not blue.", "Fire is hot."])
    ], method="cure-llm", judge_mode="legacy", llm_client=fake)[0]
    assert row["claim_count"] == 2 and row["actual"] == "UNKNOWN"
    assert row["decided_by"] == "none" and row["model_error_counts"] == {"timeout": 1}
    assert row["model_calls"] == 2


def test_llm_multi_claim_calls_errors_and_mixed_true_attribution():
    rows = run_external.evaluate_rows([
        item("mixed", claim="The sky is blue. Water is hot.",
             evidence=["The sky is blue.", "Fire is hot."]),
        item("unknown", claim="Water is hot. Ice is blue.", evidence=["Fire is hot."]),
    ], method="cure-llm", judge_mode="legacy", llm_client=FakeLLM(judgment(), "bad", TimeoutError()),
        judge_guard="off", judge_confirm=False)
    assert rows[0]["actual"] == "TRUE" and rows[0]["decided_by"] == "llm_judge"
    assert rows[0]["model_calls"] == 1
    assert rows[1]["actual"] == "UNKNOWN" and rows[1]["model_calls"] == 2
    assert rows[1]["model_error_counts"] == {"format_error": 1, "timeout": 1}
    meta = result_for(rows)["meta"]
    assert meta["model_error"] == 1 and meta["model_calls"] == 3
    assert meta["model_error_counts"] == {"format_error": 1, "request_error": 0, "timeout": 1}


@pytest.mark.parametrize("label,expected", [
    ("SUPPORTED", "TRUE"), ("REFUTED", "FALSE"), ("NOT_ENOUGH_INFO", "UNKNOWN"),
    (" \nSUPPORTED\n", "TRUE"),
])
def test_llm_raw_labels_and_full_unsplit_input(label, expected):
    fake = FakeLLM(label)
    source = item(claim="Water is hot. Ice is blue.", evidence=["First.", "Second."])
    row = run_external.evaluate_rows([source], method="llm-raw", llm_client=fake)[0]
    assert row["actual"] == expected and not row["model_error"]
    assert row["model_calls"] == 1 and not row["guard_reasons"]
    messages, opts = fake.calls[0]
    assert json.loads(messages[1]["content"]) == {"claim": source["claim"], "evidence": source["evidence"]}
    assert messages[0]["content"] == llm_methods.load_raw_prompt() and opts == {"temperature": 0}


@pytest.mark.parametrize("response", ["", "supported", "TRUE", "SUPPORTED.",
    "SUPPORTED because...", '"SUPPORTED"', '{"verdict":"SUPPORTED"}', "```\nSUPPORTED\n```",
    "SUPPORTED\nREFUTED", ["SUPPORTED"]])
def test_llm_raw_format_errors(response):
    row = run_external.evaluate_rows([item()], method="llm-raw", llm_client=FakeLLM(response))[0]
    assert row["actual"] == "UNKNOWN" and row["decided_by"] == "none"
    assert row["model_error"] and row["model_error_counts"] == {"format_error": 1}


def test_llm_raw_empty_evidence_still_calls_model_and_counts_format_failure():
    fake = FakeLLM("NOT_ENOUGH_INFO", "bad")
    rows = run_external.evaluate_rows([item("empty", evidence=[]), item("bad", evidence=[])],
                                      method="llm-raw", llm_client=fake)
    assert [row["model_calls"] for row in rows] == [1, 1]
    assert [row["model_error"] for row in rows] == [False, True]


def test_llm_progress_every_100_items_is_one_stderr_line(capsys):
    fake = FakeLLM(*(["NOT_ENOUGH_INFO"] * 205))
    run_external.evaluate_rows([item(str(i)) for i in range(205)], method="llm-raw", llm_client=fake)
    output = capsys.readouterr()
    assert not output.out
    assert output.err.splitlines() == [
        f"processed={n} method=llm-raw model_calls={n} model_error=0" for n in (100, 200)]


@pytest.mark.parametrize("base_url,local", [
    ("http://localhost:11434/v1", True), ("http://127.0.0.1:11434/v1", True),
    ("http://127.0.0.2/v1", True), ("http://[::1]:8080/v1", True),
    ("http://[::ffff:127.0.0.1]/v1", True), ("http://unit.localhost./v1", True),
    ("https://model.invalid/v1", False), ("http://192.168.1.2/v1", False),
    ("https://localhost.invalid/v1", False),
])
def test_llm_local_classification_without_dns(base_url, local):
    assert llm_methods.endpoint_is_local(base_url) is local


@pytest.mark.parametrize("api_key", [None, "private-api-key"])
def test_llm_public_client_explicit_options_and_repository_key_loading(monkeypatch, api_key):
    monkeypatch.setenv("HCURE_LLM_BASE_URL", "https://ignored.invalid/v1")
    monkeypatch.setenv("HCURE_LLM_MODEL", "ignored")
    monkeypatch.setenv("HCURE_LLM_TIMEOUT", "1")
    monkeypatch.setenv("HCURE_EMBED_MODEL", "ignored-embed")
    if api_key is None:
        monkeypatch.delenv("HCURE_LLM_API_KEY", raising=False)
    else:
        monkeypatch.setenv("HCURE_LLM_API_KEY", api_key)
    client = llm_methods.create_llm_client("http://localhost:11434/v1", "tiny")
    assert isinstance(client, OpenAICompatClient)
    assert client.base_url == "http://localhost:11434/v1" and client.model == "tiny"
    assert client.timeout == 60 and client.api_key == api_key
    assert llm_methods.create_llm_client("https://unit.invalid/v1", "tiny", 17).timeout == 17


@pytest.fixture
def cli_sample(tmp_path):
    root = tmp_path / "datasets"
    source = root / "copenlu__fever_gold_evidence/valid.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text("\n".join(json.dumps({
        "id": f"item:{i}", "claim": f"PRIVATE_CLAIM_{i} is unusual.", "label": "SUPPORTS",
        "evidence": [["title", 0, f"PRIVATE_EVIDENCE_{i} is distinct."]]
    }) for i in range(4)) + "\n", encoding="utf-8")
    payload = sample.make_sample(root, "fever", "valid", n=4)
    file = tmp_path / "sample.json"
    file.write_text(json.dumps(payload), encoding="utf-8")
    return root, file, payload


@pytest.mark.parametrize("method", ["cure-llm", "llm-raw"])
@pytest.mark.parametrize("guard,confirm,local", [("strict", "on", True), ("off", "off", False)])
def test_llm_cli_privacy_default_filename_options_and_sample_prefix(
        cli_sample, tmp_path, monkeypatch, capsys, method, guard, confirm, local):
    root, file, sample_payload = cli_sample
    base_url = "http://localhost:11434/private-endpoint" if local else "https://private-host.invalid/v1"
    key = "PRIVATE_API_KEY"
    raw = f"PRIVATE_RAW_RESPONSE {base_url} {key} PRIVATE_CLAIM_0 PRIVATE_EVIDENCE_0"
    fake = FakeLLM(raw, raw)
    calls = []

    def client_factory(*args):
        calls.append(args)
        return fake

    monkeypatch.setenv("HCURE_LLM_API_KEY", key)
    monkeypatch.setattr(run_external, "create_llm_client", client_factory)
    monkeypatch.setattr(run_external, "create_scorer", lambda *a: pytest.fail("No NLI scorer"))
    monkeypatch.setattr(run_external, "ROOT", tmp_path)
    assert run_external.main([
        "--method", method, "--judge-mode", "legacy", "--dataset", "fever", "--split", "valid", "--data-root", str(root),
        "--sample", str(file), "--llm-base-url", base_url, "--llm-model", "org/model:tiny",
        "--llm-timeout", "7", "--judge-guard", guard, "--judge-confirm", confirm, "--limit", "2",
    ]) == 0
    suffix = f"_guard-{guard}_confirm-{confirm}" if method == "cure-llm" else ""
    output = tmp_path / f"eval/results/external/{method}_org_model_tiny{suffix}_fever_valid.json"
    serialized = output.read_text(encoding="utf-8")
    result = json.loads(serialized)
    assert calls == [(base_url, "org/model:tiny", 7)]
    assert [row["id"] for row in result["rows"]] == sample_payload["ids"][:2]
    assert result["meta"]["limited"] and result["meta"]["sample_n"] == 4
    assert result["meta"]["llm_local"] is local and result["meta"]["model"] == "org/model:tiny"
    assert result["meta"]["model_calls"] == 2 and result["meta"]["model_error"] == 2
    assert result["meta"]["model_error_counts"]["format_error"] == 2
    assert result["meta"]["threshold"] is None and result["meta"]["device"] is None
    assert result["meta"]["batch_size"] is None and result["sweep"] == []
    if method == "cure-llm":
        assert result["meta"]["judge_guard"] == guard
        assert result["meta"]["judge_confirm"] is (confirm == "on")
    captured = capsys.readouterr()
    for sensitive in (base_url, key, "PRIVATE_RAW_RESPONSE", "PRIVATE_CLAIM_", "PRIVATE_EVIDENCE_",
                       str(root), str(Path.home())):
        assert sensitive not in serialized + captured.out + captured.err
    run_external.validate_result(result)


def test_llm_cli_legacy_defaults_are_strict_on_and_timeout_60(cli_sample, tmp_path, monkeypatch):
    root, file, _ = cli_sample
    calls = []
    monkeypatch.setattr(run_external, "ROOT", tmp_path)
    monkeypatch.setattr(run_external, "create_llm_client",
                        lambda *args: calls.append(args) or FakeLLM(judgment("NOT_ENOUGH_INFO")))
    assert run_external.main([
        "--method", "cure-llm", "--judge-mode", "legacy", "--dataset", "fever", "--split", "valid", "--data-root", str(root),
        "--sample", str(file), "--llm-base-url", "http://localhost/v1", "--llm-model", "tiny", "--limit", "1",
    ]) == 0
    output = tmp_path / "eval/results/external/cure-llm_tiny_guard-strict_confirm-on_fever_valid.json"
    meta = json.loads(output.read_text())["meta"]
    assert calls == [("http://localhost/v1", "tiny", 60)]
    assert meta["judge_guard"] == "strict" and meta["judge_confirm"] is True
    assert meta["model_calls"] == 1 and meta["model_error"] == 0


@pytest.mark.parametrize("model,slug", [("qwen3:8b", "qwen3_8b"), ("org/model v1", "org_model_v1"),
    ("tiny.v2-8b_Q4", "tiny.v2-8b_Q4"), ("한국어", "model"), ("../../tiny", "tiny")])
def test_llm_safe_filename_rule(model, slug):
    assert llm_methods.llm_run_name("cure-llm", model, judge_mode="legacy") == f"cure-llm_{slug}_guard-strict_confirm-on"
    assert llm_methods.llm_run_name("llm-raw", model) == f"llm-raw_{slug}"


@pytest.mark.parametrize("options", [
    [], ["--llm-base-url", "http://localhost/v1"], ["--llm-model", "tiny"],
    ["--llm-base-url", "file:///private", "--llm-model", "tiny"],
    ["--llm-base-url", "http://user:key@localhost/v1", "--llm-model", "tiny"],
    ["--llm-base-url", "http://localhost/v1", "--llm-model", "tiny", "--llm-timeout", "nan"],
    ["--llm-base-url", "http://localhost/v1", "--llm-model", "tiny", "--llm-timeout", "0"],
    ["--llm-base-url", "http://localhost/v1", "--llm-model", "/Users/private/model"],
])
def test_llm_invalid_cli_options_before_client(cli_sample, monkeypatch, options):
    root, file, _ = cli_sample
    monkeypatch.setattr(run_external, "create_llm_client", lambda *a: pytest.fail("No client construction"))
    with pytest.raises(SystemExit) as exc:
        run_external.main(["--method", "cure-llm", "--dataset", "fever", "--split", "valid",
                           "--data-root", str(root), "--sample", str(file), *options])
    assert exc.value.code == 2


@pytest.mark.parametrize("extra", [
    {"guard_reasons": ["term_mismatch:PRIVATE_SOURCE"]},
    {"model_error_counts": {"timeout:PRIVATE_ENDPOINT": 1}},
    {"decided_by": "PRIVATE_RAW_RESPONSE"},
    {"scores": {"raw_response": "private"}},
])
def test_llm_result_writer_rejects_unsafe_diagnostics(tmp_path, extra):
    with pytest.raises(ValueError):
        run_external.write_result({"rows": [{"id": "safe", **extra}]}, tmp_path / "result.json")
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("extra", [{"api_key": "secret"}, {"base_url": "http://localhost/v1"},
                                   {"anything": "https://private.invalid/v1"}])
def test_llm_result_writer_rejects_credentials_and_urls(tmp_path, extra):
    with pytest.raises(ValueError):
        run_external.write_result({"rows": [], "meta": extra}, tmp_path / "result.json")

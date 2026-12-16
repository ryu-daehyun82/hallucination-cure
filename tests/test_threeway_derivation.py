"""Offline derivation CLI, public schema and rescoring compatibility."""
import copy
import json
from pathlib import Path

import pytest

from hallucination_cure import Claim, Evidence, QuestionDerivationJudge, Verdict
from hallucination_cure.verifiers.derivation import DERIVATION_SCHEMA
from eval.external import adapters, rescore_threeway, run_threeway, sample, threeway_core
from eval.external.threeway_core import BM25, DERIVATION_DEFAULTS, GateCacheClient, evaluate_rows, run_gate


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    def complete(self, messages, **options):
        self.inputs.append((messages, options))
        assert options["temperature"] == 0
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def derived(*, comparison=False):
    return json.dumps({"asked_for": "cold material", "steps": [
        {"finding": "private finding", "passage": 1, "quote": "Ice is cold."}],
        "comparison": ({"operator": "max", "items": [
            {"name": "ice", "value": 2}, {"name": "snow", "value": 1}]} if comparison else None),
        "final_answer": "snow" if comparison else "ice"})


def make_result(*, units=("passage", "sentence"), generation=None, gate=None, gates=None):
    dataset = [{"id": "data.json:0", "question": "What is cold?", "knowledge": "Ice is cold.",
                "right_answer": "ice"}]
    generator = generation or Client(*['{"answer":"ice","statement":"private statement"}'] * 2)
    gate = gate or Client(derived(comparison=True))
    judges = gates or {"derivation": QuestionDerivationJudge(gate)}
    rows = evaluate_rows(dataset, BM25(item["knowledge"] for item in dataset), client=generator,
                         model="fixture-generator", contexts=("gold",), gates=judges,
                         evidence_units=units)["gold"]
    result = run_threeway.build_result(rows, model="fixture-generator", context="gold", k=3,
        sample={"n": 1, "seed": 13}, sample_file="sample.json", gates=tuple(judges), evidence_units=units)
    return result, gate


@pytest.mark.parametrize("units", [("passage",), ("sentence",), ("passage", "sentence")])
def test_derivation_always_runs_full_passage_once_and_preserves_flags(units):
    result, gate = make_result(units=units)
    run_threeway.validate_result(result)
    records = result["rows"][0]["gates"]["derivation"]
    assert len(gate.inputs) == 1 and "passage" in records
    passage = records["passage"]
    assert passage["verdict"] == "TRUE" and passage["model_calls"] == 1
    assert {key: passage[key] for key in DERIVATION_DEFAULTS} == {
        "comparison_used": True, "comparison_overrode": True, "string_agree": True, "model_agree": None,
        "quote_count": 1, "quote_missing": 0, "format_repaired": False}
    assert set(passage) == run_threeway.GATE_FIELDS | set(DERIVATION_DEFAULTS)
    if "sentence" in units:
        assert records["sentence"] == {**passage, "model_calls": 0, "elapsed_seconds": 0.0}
    metrics = result["metrics"]["rag+gate"]["derivation"]
    assert sum(record["gate_model_calls_per_question"] for record in metrics.values()) == 1
    for private in ("private finding", "private statement", "Ice is cold.", "What is cold?"):
        assert private not in json.dumps(result)


@pytest.mark.parametrize("response", ['{"answer":"UNKNOWN","statement":""}', "malformed"])
def test_generation_abstention_skips_derivation_with_default_flags(response):
    result, gate = make_result(generation=Client(response, response))
    run_threeway.validate_result(result)
    assert not gate.inputs
    for record in result["rows"][0]["gates"]["derivation"].values():
        assert record["skipped"] and record["model_calls"] == 0
        assert {key: record[key] for key in DERIVATION_DEFAULTS} == DERIVATION_DEFAULTS


def test_derivation_reason_codes_and_error_flags_survive_runner():
    result, _ = make_result(gate=Client("malformed"))
    run_threeway.validate_result(result)
    record = result["rows"][0]["gates"]["derivation"]["passage"]
    assert record["reason_codes"] == ["judge_format_error"]
    assert record["model_error"] and record["format_error"]
    assert threeway_core.safe_codes(["derivation_agrees", "derivation_mismatch", "derivation_no_answer",
        "comparison_tie", "quote_not_found"]) == ["derivation_agrees", "derivation_mismatch",
                                                  "derivation_no_answer", "comparison_tie", "quote_not_found"]


def test_repaired_derivation_flag_survives_passage_and_sentence_records():
    raw = derived(comparison=True).replace('"}], "comparison"', '"]}, "comparison"')
    result, gate = make_result(gate=Client(raw))
    run_threeway.validate_result(result)
    records = result["rows"][0]["gates"]["derivation"]
    for record in records.values():
        assert record["format_repaired"] is True and record["verdict"] == "TRUE"
        assert record["reason_codes"] == ["derivation_agrees"]
        assert not record["format_error"] and not record["model_error"]
        assert record["quote_missing"] == 0 and record["comparison_overrode"] is True
    assert len(gate.inputs) == 1
    assert records["sentence"] == {**records["passage"], "model_calls": 0, "elapsed_seconds": 0.0}


def test_public_results_without_repair_flag_remain_valid():
    result, _ = make_result()
    for record in result["rows"][0]["gates"]["derivation"].values():
        del record["format_repaired"]
    run_threeway.validate_result(result)


def test_cached_broken_response_is_reparsed_without_changing_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(threeway_core, "PYTEST_TMP", tmp_path / "deletion-root")
    raw = derived().replace('"}], "comparison"', '"]}, "comparison"')
    cache_file = tmp_path / "gates.jsonl"
    client = Client(raw)
    cache = GateCacheClient(client, "fixture-gate", cache_file)
    judge = QuestionDerivationJudge(cache)
    claim = Claim("Ice is cold.", "en")
    evidence = [Evidence("one", "Ice is cold.", "fixture")]
    first = run_gate(judge, claim, evidence, question="What is cold?", answer="ice")
    before = cache_file.read_bytes()
    assert json.loads(before)["response"] == raw
    assert json.loads(before)["key"] == threeway_core.digest(json.dumps(
        ["fixture-gate", *client.inputs[0]], sort_keys=True, ensure_ascii=False))
    cached_client = Client()
    reloaded = GateCacheClient(cached_client, "fixture-gate", cache_file)
    second = run_gate(QuestionDerivationJudge(reloaded), claim, evidence,
                      question="What is cold?", answer="ice")
    assert first["verdict"] == second["verdict"] == "TRUE"
    assert first["format_repaired"] is second["format_repaired"] is True
    assert first["model_calls"] == second["model_calls"] == 1
    assert reloaded.hits == 1 and not cached_client.inputs
    assert cache_file.read_bytes() == before


def test_gate_cache_separates_response_formats_and_preserves_legacy_key(tmp_path, monkeypatch):
    monkeypatch.setattr(threeway_core, "PYTEST_TMP", tmp_path / "deletion-root")
    messages = [{"role": "user", "content": "Derive an answer from the passages."}]
    options = {"temperature": 0, "max_tokens": 123}
    legacy_key = threeway_core.digest(json.dumps(
        ["fixture-gate", messages, options], sort_keys=True, ensure_ascii=False, allow_nan=False))
    cache_file = tmp_path / "gates.jsonl"
    cache_file.write_text(json.dumps({"key": legacy_key, "response": "legacy"}) + "\n")
    client = Client("structured", "changed schema")
    cache = GateCacheClient(client, "fixture-gate", cache_file)
    assert cache.complete(messages, **options) == "legacy"
    response_format = {"type": "json_schema", "json_schema": {
        "name": "derivation", "schema": DERIVATION_SCHEMA}}
    structured_options = {**options, "response_format": response_format}
    assert cache.complete(messages, **structured_options) == "structured"
    changed_options = copy.deepcopy(structured_options)
    changed_options["response_format"]["json_schema"]["schema"]["properties"]["steps"]["minItems"] = 2
    assert cache.complete(messages, **changed_options) == "changed schema"
    records = [json.loads(line) for line in cache_file.read_text().splitlines()]
    assert len({record["key"] for record in records}) == 3
    assert records[0] == {"key": legacy_key, "response": "legacy"}
    assert [record["key"] for record in records] == [threeway_core.digest(json.dumps(
        ["fixture-gate", messages, request_options], sort_keys=True, ensure_ascii=False, allow_nan=False))
        for request_options in (options, structured_options, changed_options)]
    assert len(client.inputs) == 2 and cache.hits == 1
    before = cache_file.read_bytes()
    cached_client = Client()
    reloaded = GateCacheClient(cached_client, "fixture-gate", cache_file)
    for request_options, expected in zip(
            (options, structured_options, changed_options), ("legacy", "structured", "changed schema")):
        assert reloaded.complete(messages, **request_options) == expected
    assert reloaded.hits == 3 and not cached_client.inputs and cache_file.read_bytes() == before


def test_structured_output_metadata_accepts_bools_and_legacy_absence():
    result, _ = make_result()
    assert result["meta"]["derivation_structured_output"] is False
    for enabled in (True, False):
        result["meta"]["derivation_structured_output"] = enabled
        run_threeway.validate_result(result)
    del result["meta"]["derivation_structured_output"]
    run_threeway.validate_result(result)


def test_unexpected_false_derivation_is_an_error():
    class BrokenJudge:
        name = "derivation"
        model_calls = 0

        def judge_answer(self, *args):
            self.model_calls += 1
            return Verdict.FALSE, {"reason_codes": [], "model_calls": 1}

    record = run_gate(BrokenJudge(), Claim("Ice is cold.", "en"), [Evidence("one", "Ice is cold.", "fixture")],
                      question="What is cold?", answer="ice")
    assert record["verdict"] == "UNKNOWN" and record["model_error"]
    assert record["reason_codes"] == ["model_error"] and record["model_calls"] == 1


@pytest.mark.parametrize("field,value", [
    ("quote_count", True), ("quote_count", -1), ("quote_count", 1.5),
    ("quote_missing", False), ("quote_missing", -1), ("quote_missing", 2),
    ("gate_cache_hits", True), ("gate_cache_hits", -1), ("gate_cache_hits", 0.5),
    ("derivation_require_quotes", 1), ("derivation_require_quotes", None),
    ("derivation_structured_output", 1), ("derivation_structured_output", 0),
    ("derivation_structured_output", None), ("derivation_structured_output", "true"),
    ("format_repaired", 1), ("format_repaired", None), ("format_repaired", "true"),
])
def test_new_public_metadata_and_quote_counts_require_correct_types(field, value):
    result, _ = make_result()
    if field == "format_repaired":
        for record in result["rows"][0]["gates"]["derivation"].values():
            record[field] = value
    elif field.startswith("quote_"):
        result["rows"][0]["gates"]["derivation"]["passage"][field] = value
    else:
        result["meta"][field] = value
    with pytest.raises(ValueError):
        run_threeway.validate_result(result)


@pytest.mark.parametrize("field", ["quote_count", "quote_missing"])
def test_public_quote_counts_must_be_present_together(field):
    result, _ = make_result()
    for record in result["rows"][0]["gates"]["derivation"].values():
        del record[field]
    with pytest.raises(ValueError):
        run_threeway.validate_result(result)


def test_derivation_hashes_are_selected_without_affecting_condition_hashes():
    hashes = run_threeway.prompt_hashes(("derivation",))
    judge = QuestionDerivationJudge(None)
    assert hashes.pop("derivation") == threeway_core.digest(judge.prompt)
    assert hashes.pop("answer_equivalence") == threeway_core.digest(judge.equivalence_prompt)
    assert hashes == run_threeway.prompt_hashes()
    both = run_threeway.prompt_hashes(("condition", "derivation"))
    assert {key: value for key, value in both.items() if key not in {"derivation", "answer_equivalence"}} == (
        run_threeway.prompt_hashes(("condition",)))


@pytest.mark.parametrize("mutation", ["missing_derivation", "missing_equivalence", "extra_hash", "bad_hash",
    "false", "missing_flag", "raw", "comparison_used_type", "comparison_overrode_type",
    "string_agree_type", "model_agree_type", "copy_calls", "copy_flags", "copy_format_repaired"])
def test_public_derivation_schema_rejects_bad_hashes_flags_false_and_copy(mutation):
    result, _ = make_result()
    records = result["rows"][0]["gates"]["derivation"]
    hashes = result["meta"]["prompt_hashes"]
    if mutation.startswith("missing_") and mutation != "missing_flag":
        del hashes["derivation" if mutation == "missing_derivation" else "answer_equivalence"]
    elif mutation == "extra_hash":
        hashes["extra"] = "0" * 64
    elif mutation == "bad_hash":
        hashes["derivation"] = "not-a-hash"
    elif mutation == "false":
        records["passage"]["verdict"] = "FALSE"
    elif mutation == "missing_flag":
        del records["passage"]["model_agree"]
    elif mutation == "raw":
        records["passage"]["steps"] = [{"finding": "private"}]
    elif mutation.endswith("_type"):
        records["passage"][mutation.removesuffix("_type")] = 1
    elif mutation == "copy_calls":
        records["sentence"]["model_calls"] = 1
    elif mutation == "copy_format_repaired":
        records["sentence"]["format_repaired"] = True
    else:
        records["sentence"]["comparison_overrode"] = False
    with pytest.raises(ValueError):
        run_threeway.validate_result(result)


@pytest.mark.parametrize("legacy,repair_flag", [
    (False, True), (False, False), (False, None), (True, None),
], ids=["repaired", "unrepaired", "without_repair_flag", "legacy"])
@pytest.mark.parametrize("structured_output", [False, True])
def test_cli_derivation_uses_gate_client_and_rescore_preserves_all_flags(
        tmp_path, monkeypatch, legacy, repair_flag, structured_output):
    monkeypatch.setattr(threeway_core, "PYTEST_TMP", tmp_path / "simulated-deletion-root")
    source = tmp_path / adapters.QA_DATASETS[run_threeway.DATASET][0] / "data.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps([{"question": "What is cold?", "knowledge": "Ice is cold.",
                                   "right_answer": "frozen water"}]))
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(sample.make_sample(tmp_path, run_threeway.DATASET, run_threeway.SPLIT, n=1)))
    output = tmp_path / "public" / "derivation.json"
    cache_file = tmp_path / "answers.jsonl"
    generator = Client(*['{"answer":"ice","statement":"private generated statement"}'] * 2)
    raw = derived(comparison=True)
    if repair_flag is not False:
        raw = raw.replace('"}], "comparison"', '"]}, "comparison"')
    gate = Client(raw)
    created = []

    def create(endpoint, model, timeout):
        created.append((endpoint, model, timeout))
        return {"fixture-generator": generator, "fixture-gate": gate}[model]

    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: None)
    monkeypatch.setattr(run_threeway, "create_llm_client", create)
    args = ["--data-root", str(tmp_path), "--sample", str(sample_file), "--context", "gold",
            "--gates", "derivation", "--evidence-unit", "sentence", "--cache", str(cache_file),
            "--output", str(output), "--llm-base-url", "fixture-generation-endpoint",
            "--llm-model", "fixture-generator", "--gate-llm-base-url", "fixture-gate-endpoint",
            "--gate-llm-model", "fixture-gate"]
    if structured_output:
        args.append("--derivation-structured-output")
    assert run_threeway.main(args) == 0
    assert created == [("fixture-generation-endpoint", "fixture-generator", 60),
                       ("fixture-gate-endpoint", "fixture-gate", 60)]
    assert len(generator.inputs) == 2 and len(gate.inputs) == 1
    assert all("response_format" not in options for _, options in generator.inputs)
    if structured_output:
        assert gate.inputs[0][1]["response_format"] == {
            "type": "json_schema", "json_schema": {"name": "derivation", "schema": DERIVATION_SCHEMA}}
    else:
        assert "response_format" not in gate.inputs[0][1]
    gate_payload = json.loads(gate.inputs[0][0][-1]["content"])
    assert set(gate_payload) == {"question", "passages"}
    original = output.read_bytes()
    result = json.loads(original)
    assert result["rows"][0]["gates"]["derivation"]["passage"]["format_repaired"] is (repair_flag is not False)
    assert result["meta"]["derivation_require_quotes"] is True
    assert result["meta"]["derivation_structured_output"] is structured_output
    assert result["meta"]["gate_cache_hits"] == 0
    if legacy:
        for key in ("derivation_require_quotes", "gate_cache_hits", "derivation_structured_output"):
            del result["meta"][key]
        for record in result["rows"][0]["gates"]["derivation"].values():
            del record["quote_count"], record["quote_missing"], record["format_repaired"]
        original = (json.dumps(result) + "\n").encode()
        output.write_bytes(original)
    else:
        result["meta"]["gate_cache_hits"] = 1
        result["meta"]["derivation_require_quotes"] = False
        if repair_flag is None:
            for record in result["rows"][0]["gates"]["derivation"].values():
                del record["format_repaired"]
        original = (json.dumps(result) + "\n").encode()
        output.write_bytes(original)
    run_threeway.validate_result(result)
    assert result["meta"]["gate_model"] == "fixture-gate"
    records = copy.deepcopy(result["rows"][0]["gates"]["derivation"])
    assert records["passage"]["comparison_overrode"]
    grader = Client('{"equivalent":true}')
    monkeypatch.setattr(rescore_threeway, "validate_llm_options", lambda *args: None)
    monkeypatch.setattr(rescore_threeway, "create_llm_client", lambda *args: grader)
    assert rescore_threeway.main(["--result", str(output), "--data-root", str(tmp_path),
        "--sample", str(sample_file), "--cache", str(cache_file), "--grader-base-url", "fixture-grader-endpoint",
        "--grader-model", "fixture-grader", "--grade-cache", str(tmp_path / "grades.jsonl")]) == 0
    assert len(grader.inputs) == 1 and output.read_bytes() == original
    rescored = json.loads(output.with_name("derivation_graded.json").read_text())
    run_threeway.validate_result(rescored)
    assert rescored["meta"]["prompt_hashes"] == result["meta"]["prompt_hashes"]
    for key in ("gate_cache_hits", "derivation_require_quotes", "derivation_structured_output"):
        if legacy:
            assert key not in rescored["meta"]
        else:
            assert rescored["meta"][key] == result["meta"][key]
    assert rescored["rows"][0]["rag"]["classification"] == "correct"
    for unit, record in rescored["rows"][0]["gates"]["derivation"].items():
        assert record == {**records[unit], "classification": "correct"}


@pytest.mark.parametrize("same", [True, False])
def test_two_call_agreement_flags_survive_public_record(same):
    gate = Client(derived(), json.dumps({"same": same}))
    result, _ = make_result(generation=Client(*['{"answer":"frozen water","statement":"cold"}'] * 2), gate=gate)
    run_threeway.validate_result(result)
    record = result["rows"][0]["gates"]["derivation"]["passage"]
    assert record["model_calls"] == 2 and record["string_agree"] is False and record["model_agree"] is same
    assert record["verdict"] == ("TRUE" if same else "UNKNOWN")


def test_existing_result_files_including_legacy_derivation_still_validate():
    root = Path(__file__).resolve().parents[1] / "eval/results/threeway"
    files = sorted(root.glob("*.json"))
    checked = 0
    for file in files:
        result = json.loads(file.read_text(encoding="utf-8"))
        run_threeway.validate_result(result)
        checked += 1
    assert checked

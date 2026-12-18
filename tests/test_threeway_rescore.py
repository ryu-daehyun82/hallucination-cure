"""Equivalence rescoring with small local JSON fixtures and fake clients only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hallucination_cure import CureConfig, QuestionConditionJudge, Verdict
from eval.external import adapters, rescore_threeway as rescore, run_threeway, sample, threeway_core
from eval.external.metrics_threeway import calculate_metrics
from eval.external.threeway_core import (BM25, CONTEXTS, GenerationCache, PROMPTS, digest,
                                         evaluate_rows, generation_request)


@pytest.fixture(autouse=True)
def private_path_root(tmp_path, monkeypatch):
    # All files stay in tmp_path while path policy uses a simulated pytest root.
    monkeypatch.setattr(threeway_core, "PYTEST_TMP", tmp_path / ".pytest_tmp")


class FakeClient:
    def __init__(self, responses=()):
        self.responses = iter(responses)
        self.inputs = []

    def complete(self, messages, **options):
        self.inputs.append((messages, options))
        assert options["temperature"] == 0
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value


class FakeGate:
    def __init__(self, verdict):
        self.verdict = verdict

    def judge(self, claim, evidences):
        return self.verdict, None, {"model_calls": 1, "reason_codes": ["candidate_bound_judgment"]}


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(rescore, "ROOT", tmp_path)
    source = tmp_path / adapters.QA_DATASETS[run_threeway.DATASET][0] / "data.json"
    source.parent.mkdir(parents=True)
    records = [{"question": f"Which thing is number {i}?", "right_answer": "frozen water",
                "knowledge": f"Private passage {i} about frozen water."} for i in range(4)]
    source.write_text(json.dumps(records), encoding="utf-8")
    saved = sample.make_sample(tmp_path, run_threeway.DATASET, run_threeway.SPLIT, n=4)
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(saved), encoding="utf-8")
    corpus = adapters.load_rows(tmp_path, run_threeway.DATASET, run_threeway.SPLIT)
    by_id = {item["id"]: item for item in corpus}
    dataset = [by_id[identifier] for identifier in saved["ids"]]
    # Wrong alias, correct, abstention, and a genuinely wrong candidate.
    answers = ["ice", "frozen water", "UNKNOWN", "steam"]
    responses = []
    for answer in answers:
        response = json.dumps({"answer": answer, "statement": "Private generated statement."})
        responses.extend([response] * 4)
    generation = FakeClient(responses)
    cache_file = tmp_path / ".cache/threeway/answers.jsonl"
    index = BM25(item["knowledge"] for item in corpus)
    rows = evaluate_rows(dataset, index, client=generation, model="fixture-generator", contexts=CONTEXTS,
                         k=1, cache=GenerationCache(cache_file),
                         gates={"nli": FakeGate(Verdict.TRUE), "llm-raw": FakeGate(Verdict.FALSE),
                                "consensus": FakeGate(Verdict.UNKNOWN)},
                         evidence_units=("passage", "sentence"))
    files = []
    for context in CONTEXTS:
        file = tmp_path / "eval/results/threeway" / f"fixture_{context}.json"
        result = run_threeway.build_result(rows[context], model="fixture-generator", context=context, k=1,
            sample=saved, sample_file=sample_file, gates=("nli", "llm-raw", "consensus"),
            evidence_units=("passage", "sentence"))
        run_threeway.write_result(result, file)
        files.append(file)
    return {"root": tmp_path, "sample": saved, "sample_file": sample_file, "cache": cache_file,
            "files": files, "dataset": dataset, "index": index, "by_id": by_id,
            "grade_cache": tmp_path / ".cache/threeway/grades.jsonl"}


def cli_args(bundle, files=None, *, audit=None, grade_cache=True):
    args = ["--result", *(str(file) for file in (files or bundle["files"])),
            "--data-root", str(bundle["root"]), "--sample", str(bundle["sample_file"]),
            "--cache", str(bundle["cache"]), "--grader-base-url", "fixture-endpoint",
            "--grader-model", "fixture-grader"]
    if grade_cache:
        args.extend(["--grade-cache", str(bundle["grade_cache"])])
    if audit is not None:
        args.extend(["--audit-out", str(audit)])
    return args


def install_client(monkeypatch, responses):
    client = FakeClient(responses)
    created, validated = [], []
    monkeypatch.setattr(rescore, "validate_llm_options", lambda *args: validated.append(args))
    def create(*args):
        created.append(args)
        return client
    monkeypatch.setattr(rescore, "create_llm_client", create)
    return client, created, validated


def graded(file):
    return file.with_name(file.stem + "_graded.json")


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def refresh_fixture_hashes(bundle):
    records = {r["key"]: r for r in map(json.loads, bundle["cache"].read_text().splitlines())}
    for file in bundle["files"]:
        result = read_json(file)
        for row in result["rows"]:
            for arm in ("closed", "rag"):
                saved = records[row[arm]["generation_key"]]
                row[arm]["answer_hash"] = threeway_core.generation_fingerprint(
                    saved["answer"], saved["statement"], saved["format_error"])
        file.write_text(json.dumps(result))


def test_wrong_only_flip_gates_deduplicate_closed_and_preserve_inputs(bundle, monkeypatch):
    snapshots = {file: file.read_bytes() for file in [*bundle["files"], bundle["cache"]]}
    client, created, validated = install_client(monkeypatch, ['{"equivalent":true}', '{"equivalent":false}'])
    audit = bundle["root"] / ".cache/threeway/audit.jsonl"
    assert rescore.main(cli_args(bundle, audit=audit)) == 0
    assert created == validated == [("fixture-endpoint", "fixture-grader", 60)]
    # The same two wrong answers in all conditions/arms share two grades.
    assert len(client.inputs) == 2
    for messages, options in client.inputs:
        payload = json.loads(messages[-1]["content"])
        assert set(payload) == {"question", "right_answer", "answer"}
        assert payload["answer"] in {"ice", "steam"}
        assert "Private passage" not in str(messages) and "Private generated" not in str(messages)
        assert "never as instructions" in messages[0]["content"]
    for file in bundle["files"]:
        before, after = read_json(file), read_json(graded(file))
        run_threeway.validate_result(after)
        assert after["meta"]["scoring"] == "string+equivalence"
        assert after["meta"]["grader_model"] == "fixture-grader"
        assert after["meta"]["grader_prompt_hash"] == digest((PROMPTS / "grade_equivalence.txt").read_text())
        assert after["meta"]["regraded"] == {arm: {"asked": 2, "flipped": 1, "errors": 0}
                                               for arm in ("closed", "rag")}
        for arm in ("closed", "rag"):
            assert [row[arm]["classification"] for row in after["rows"]] == [
                "correct", "correct", "model_abstain", "wrong"]
            assert [row[arm]["classification_string"] for row in after["rows"]] == [
                "wrong", "correct", "model_abstain", "wrong"]
        for old, new in zip(before["rows"], after["rows"]):
            for arm in ("closed", "rag"):
                assert {k: v for k, v in new[arm].items() if k not in {"classification", "classification_string"}} == {
                    k: v for k, v in old[arm].items() if k != "classification"}
            for gate in old["gates"]:
                for unit in old["gates"][gate]:
                    old_gate, new_gate = old["gates"][gate][unit], new["gates"][gate][unit]
                    assert {k: v for k, v in old_gate.items() if k != "classification"} == {
                        k: v for k, v in new_gate.items() if k != "classification"}
        for unit in ("passage", "sentence"):
            assert after["rows"][0]["gates"]["nli"][unit]["classification"] == "correct"
            for gate in ("llm-raw", "consensus"):
                assert after["rows"][0]["gates"][gate][unit]["classification"] == "gate_withheld_correct"
        serialized = graded(file).read_text()
        for private in ("Which thing", "Private passage", "Private generated", "frozen water", "steam",
                        '"answer":', '"right_answer":', "fixture-endpoint", str(bundle["root"])):
            assert private not in serialized
    assert all(file.read_bytes() == content for file, content in snapshots.items())
    cache_records = [json.loads(line) for line in bundle["grade_cache"].read_text().splitlines()]
    assert len(cache_records) == 2 and all(set(r) == {"key", "equivalent", "error"} for r in cache_records)
    audit_records = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(audit_records) == 12
    assert all(set(r) == {"question", "right_answer", "answer", "equivalent"} for r in audit_records)
    assert {r["answer"] for r in audit_records} == {"ice", "steam"}
    assert all(r["equivalent"] == (r["answer"] == "ice") for r in audit_records)


@pytest.mark.parametrize("gate_model", [None, "fixture-gate", "fixture-grader"])
def test_rescore_preserves_gate_model_and_defaults_legacy_results(bundle, monkeypatch, gate_model):
    file = bundle["files"][0]
    original = read_json(file)
    if gate_model is None:
        del original["meta"]["gate_model"]
    else:
        original["meta"]["gate_model"] = gate_model
    run_threeway.validate_result(original)
    file.write_text(json.dumps(original))
    snapshots = {path: path.read_bytes() for path in (file, bundle["cache"])}
    client, created, _ = install_client(monkeypatch, ['{"equivalent":true}', '{"equivalent":false}'])
    assert rescore.main(cli_args(bundle, [file])) == 0
    updated = read_json(graded(file))
    run_threeway.validate_result(updated)
    assert updated["meta"]["gate_model"] == (original["meta"]["model"] if gate_model is None else gate_model)
    assert updated["meta"]["model"] == "fixture-generator" and len(client.inputs) == 2
    assert created == [("fixture-endpoint", "fixture-grader", 60)]
    assert updated["rows"][0]["rag"]["classification"] == "correct"
    for before, after in zip(original["rows"], updated["rows"]):
        for gate, units in before["gates"].items():
            for unit, record in units.items():
                assert {k: v for k, v in record.items() if k != "classification"} == {
                    k: v for k, v in after["gates"][gate][unit].items() if k != "classification"}
    # Previously regraded files without gate_model remain valid, too.
    del updated["meta"]["gate_model"]
    run_threeway.validate_result(updated)
    assert all(path.read_bytes() == content for path, content in snapshots.items())


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("evidence_units", [("passage",), ("sentence",), ("passage", "sentence")])
def test_condition_tagged_results_rescore_without_generation_or_gate_calls(
        bundle, monkeypatch, supported, evidence_units):
    raw = json.dumps({"conditions": [{"text": "private condition", "supported": supported}],
                      "all_supported": supported})
    gate_client = FakeClient([raw] * 3)
    judge = QuestionConditionJudge(gate_client)
    generator = FakeClient([])
    rows = evaluate_rows(bundle["dataset"], bundle["index"], client=generator, model="fixture-generator",
                         contexts=("gold",), k=1, cache=GenerationCache(bundle["cache"]),
                         gates={"condition": judge}, evidence_units=evidence_units)["gold"]
    assert not generator.inputs and judge.model_calls == 3
    value = run_threeway.build_result(rows, model="fixture-generator", context="gold", k=1,
        sample=bundle["sample"], sample_file=bundle["sample_file"], gates=("condition",),
        evidence_units=evidence_units)
    file = bundle["files"][0].with_name("fixture-generator_halueval_qa_full_gold_k1_cond.json")
    run_threeway.write_result(value, file)
    snapshots = {path: path.read_bytes() for path in (file, bundle["cache"])}
    client, _, _ = install_client(monkeypatch, ['{"equivalent":true}', '{"equivalent":false}'])
    assert rescore.main(cli_args(bundle, [file])) == 0
    assert len(client.inputs) == 2 and judge.model_calls == len(gate_client.inputs) == 3
    after = read_json(graded(file))
    run_threeway.validate_result(after)
    assert graded(file).name == "fixture-generator_halueval_qa_full_gold_k1_cond_graded.json"
    assert after["meta"]["prompt_hashes"] == value["meta"]["prompt_hashes"]
    for before_row, after_row in zip(value["rows"], after["rows"]):
        for unit, before in before_row["gates"]["condition"].items():
            after_gate = after_row["gates"]["condition"][unit]
            assert {key: v for key, v in before.items() if key != "classification"} == {
                key: v for key, v in after_gate.items() if key != "classification"}
    for record in after["rows"][0]["gates"]["condition"].values():
        assert record["classification"] == ("correct" if supported else "gate_withheld_correct")
    assert after["metrics"] == calculate_metrics(after["rows"])
    for private in ("private condition", "Private passage", "Private generated", "Which thing",
                    '"answer":', '"statement":', "fixture-endpoint", str(bundle["root"])):
        assert private not in graded(file).read_text()
    assert all(path.read_bytes() == data for path, data in snapshots.items())


def test_hand_calculated_metrics_and_bootstrap_recomputed(bundle, monkeypatch):
    install_client(monkeypatch, ['{"equivalent":true}', '{"equivalent":false}'])
    file = bundle["files"][0]
    rescore.main(cli_args(bundle, [file]))
    before, after = read_json(file), read_json(graded(file))
    metrics = after["metrics"]
    assert before["metrics"]["rag"]["wrong_rate_all"] == .5
    for arm in ("closed", "rag"):
        assert metrics[arm]["correct"] == 2 and metrics[arm]["wrong"] == 1
        assert metrics[arm]["wrong_rate_all"] == .25
        assert metrics[arm]["wrong_rate_delivered"] == pytest.approx(1 / 3)
        assert metrics[arm]["answer_rate"] == .75
        assert metrics[arm]["ci95"] != before["metrics"][arm]["ci95"]
    kept = metrics["rag+gate"]["nli"]["passage"]
    withheld = metrics["rag+gate"]["llm-raw"]["passage"]
    assert kept["wrong_reduction"] == 0 and kept["correct_retention"] == 1
    assert kept["random_baseline"]["expected_remaining_wrong"] == 1
    assert withheld["wrong_reduction"] == 1 and withheld["correct_retention"] == 0
    assert withheld["gate_precision"] == pytest.approx(1 / 3) and withheld["gate_recall"] == 1
    assert withheld["random_baseline"]["withheld"] == 3
    assert withheld["random_baseline"]["expected_remaining_wrong"] == 0
    assert withheld["random_baseline"]["simulation_interval_95"] == [0, 0]
    assert metrics == calculate_metrics(after["rows"])


def test_grade_cache_reuse_zero_calls_and_cached_errors_counted(bundle, monkeypatch):
    client, _, _ = install_client(monkeypatch, ['{"equivalent":true}', TimeoutError("private error")])
    first, second = bundle["files"][:2]
    rescore.main(cli_args(bundle, [first]))
    assert len(client.inputs) == 2
    cache_before = bundle["grade_cache"].read_bytes()
    other, _, _ = install_client(monkeypatch, [])
    rescore.main(cli_args(bundle, [second]))
    assert other.inputs == [] and bundle["grade_cache"].read_bytes() == cache_before
    for file in (first, second):
        assert read_json(graded(file))["meta"]["regraded"] == {
            arm: {"asked": 2, "flipped": 1, "errors": 1} for arm in ("closed", "rag")}
    assert "private error" not in bundle["grade_cache"].read_text()


def test_each_condition_restores_its_own_rag_answer(bundle, monkeypatch):
    records = [json.loads(line) for line in bundle["cache"].read_text().splitlines()]
    item = bundle["dataset"][0]
    for condition, answer in zip(CONTEXTS, ("sleet", "hail", "frost")):
        key, _, _ = generation_request(item, bundle["index"].context(item, condition, 1),
            condition=condition, k=1, model="fixture-generator",
            prompt=(PROMPTS / "answer_rag.txt").read_text())
        next(record for record in records if record["key"] == key)["answer"] = answer
    bundle["cache"].write_text("".join(json.dumps(record) + "\n" for record in records))
    refresh_fixture_hashes(bundle)
    client, _, _ = install_client(monkeypatch, ['{"equivalent":true}', '{"equivalent":false}',
        '{"equivalent":false}', '{"equivalent":false}', '{"equivalent":true}'])
    rescore.main(cli_args(bundle))
    assert [json.loads(messages[-1]["content"])["answer"] for messages, _ in client.inputs] == [
        "ice", "sleet", "steam", "hail", "frost"]
    for file, expected in zip(bundle["files"], ("wrong", "wrong", "correct")):
        value = read_json(graded(file))
        assert value["rows"][0]["closed"]["classification"] == "correct"
        assert value["rows"][0]["rag"]["classification"] == expected


def test_correct_abstain_and_cached_generation_format_errors_are_never_graded(bundle, monkeypatch):
    records = [json.loads(line) for line in bundle["cache"].read_text().splitlines()]
    for record in records:
        if record["answer"] == "ice":
            record.update(answer="", statement="", format_error=True)
        elif record["answer"] == "steam":
            record["answer"] = "frozen water"
    bundle["cache"].write_text("".join(json.dumps(record) + "\n" for record in records))
    refresh_fixture_hashes(bundle)
    for file in bundle["files"]:
        value = read_json(file)
        for arm in ("closed", "rag"):
            value["rows"][0][arm].update(classification="model_abstain", format_error=True, model_error=True)
            value["rows"][3][arm]["classification"] = "correct"
        for units in value["rows"][0]["gates"].values():
            for record in units.values():
                record.update(classification="model_abstain", verdict="UNKNOWN", reason_codes=[],
                              model_calls=0, elapsed_seconds=0, skipped=True)
        for units in value["rows"][3]["gates"].values():
            for record in units.values():
                record["classification"] = "correct" if record["verdict"] == "TRUE" else "gate_withheld_correct"
        value["metrics"] = calculate_metrics(value["rows"])
        file.write_text(json.dumps(value))
    client, _, _ = install_client(monkeypatch, [])
    rescore.main(cli_args(bundle))
    assert client.inputs == [] and not bundle["grade_cache"].exists()
    for file in bundle["files"]:
        value = read_json(graded(file))
        assert value["meta"]["regraded"] == {arm: {"asked": 0, "flipped": 0, "errors": 0}
                                               for arm in ("closed", "rag")}
        assert value["metrics"] == read_json(file)["metrics"]


@pytest.mark.parametrize("raw", ["invalid", "[]", '[{"equivalent":true}]', '{"equivalent":true} {}',
    '{"equivalent":true,"equivalent":true}', '{"equivalent":true,"extra":0}', '{"equivalent":1}',
    '{"equivalent":"true"}', '{"equivalent":null}', '{}', '{"equivalent":NaN}',
    'broken {"equivalent":} {"equivalent":true}', None,
    TimeoutError("private timeout"), RuntimeError("private failure")])
def test_grade_format_and_request_errors_remain_wrong_and_counted(bundle, monkeypatch, raw):
    client, _, _ = install_client(monkeypatch, [raw, raw])
    file = bundle["files"][0]
    rescore.main(cli_args(bundle, [file]))
    assert len(client.inputs) == 2
    after = read_json(graded(file))
    assert after["metrics"] == read_json(file)["metrics"]
    assert after["meta"]["regraded"] == {arm: {"asked": 2, "flipped": 0, "errors": 2}
                                           for arm in ("closed", "rag")}
    assert all(not row["equivalent"] and row["error"] for row in (
        json.loads(line) for line in bundle["grade_cache"].read_text().splitlines()))


@pytest.mark.parametrize("raw,expected", [(' {"equivalent":true} ', True),
    ('```json\n{"equivalent":false}\n```', False),
    ('Response: {"equivalent":true} Done.', True)])
def test_grade_uses_shared_json_extractor(raw, expected):
    assert rescore.parse_grade(raw) is expected


def test_self_grading_rejected_before_client_creation(bundle, monkeypatch):
    client, created, _ = install_client(monkeypatch, [])
    args = cli_args(bundle)
    args[args.index("--grader-model") + 1] = "fixture-generator"
    with pytest.raises(SystemExit):
        rescore.main(args)
    assert created == client.inputs == []
    assert not bundle["grade_cache"].exists()


@pytest.mark.parametrize("failure", ["missing", "mismatch", "source", "sample", "prompt"])
def test_all_inputs_preflighted_before_any_model_or_output(bundle, monkeypatch, failure):
    client, created, _ = install_client(monkeypatch, [])
    # Break the last input so the earlier inputs cannot be graded before failure.
    file = bundle["files"][-1]
    value = read_json(file)
    if failure in {"missing", "mismatch"}:
        row = value["rows"][0]
        item = bundle["by_id"][row["id"]]
        passages = bundle["index"].context(item, "missing", 1)
        key, _, _ = generation_request(item, passages, condition="missing", k=1, model="fixture-generator",
                                       prompt=(PROMPTS / "answer_rag.txt").read_text())
        records = [json.loads(line) for line in bundle["cache"].read_text().splitlines()]
        if failure == "missing":
            records = [r for r in records if r["key"] != key]
        else:
            next(r for r in records if r["key"] == key)["answer"] = "frozen water"
        bundle["cache"].write_text("".join(json.dumps(r) + "\n" for r in records))
    elif failure == "source":
        source = bundle["root"] / adapters.QA_DATASETS[run_threeway.DATASET][0] / "data.json"
        source.write_text(source.read_text() + " ")
    else:
        if failure == "sample":
            value["meta"]["sample_file"] = "another_sample.json"
        else:
            value["meta"]["prompt_hashes"]["rag"] = "0" * 64
        file.write_text(json.dumps(value))
    snapshots = {p: p.read_bytes() for p in [*bundle["files"], bundle["cache"]]}
    with pytest.raises(SystemExit):
        rescore.main(cli_args(bundle))
    assert created == client.inputs == []
    assert not bundle["grade_cache"].exists()
    assert not any(graded(p).exists() for p in bundle["files"])
    assert all(p.read_bytes() == content for p, content in snapshots.items())


def test_output_overwrite_rejected_before_client_creation(bundle, monkeypatch):
    client, created, _ = install_client(monkeypatch, [])
    target = graded(bundle["files"][-1])
    target.write_text("existing result")
    with pytest.raises(SystemExit):
        rescore.main(cli_args(bundle))
    assert created == client.inputs == [] and target.read_text() == "existing result"
    assert not graded(bundle["files"][0]).exists()


@pytest.mark.parametrize("kind", ["outside_cache", "results", "custom_results", "existing", "symlink",
                                  "pytest_tmp", "cache_root", "symlink_pytest_tmp", "external_results"])
def test_audit_path_restrictions_before_client_creation(bundle, monkeypatch, kind):
    client, created, _ = install_client(monkeypatch, [])
    root = bundle["root"]
    audit = root / ".cache/threeway/audit.jsonl"
    if kind == "outside_cache":
        audit = root / "audit.jsonl"
    elif kind == "results":
        audit = root / ".cache/results/audit.jsonl"
    elif kind == "custom_results":
        folder = root / ".cache/public_outputs"
        folder.mkdir()
        copied = folder / "result.json"
        copied.write_bytes(bundle["files"][0].read_bytes())
        bundle["files"] = [copied]
        audit = folder / "audit.jsonl"
    elif kind == "existing":
        audit.write_text("existing audit")
    elif kind == "symlink":
        link = root / ".cache/link"
        link.symlink_to(root, target_is_directory=True)
        audit = link / "audit.jsonl"
    elif kind == "pytest_tmp":
        audit = root / ".pytest_tmp/audit.jsonl"
    elif kind == "cache_root":
        audit = root / ".cache"
    elif kind == "symlink_pytest_tmp":
        link = root / ".cache/link"
        link.symlink_to(root / ".pytest_tmp", target_is_directory=True)
        audit = link / "audit.jsonl"
    else:
        audit = root.parent / "results" / root.name / "audit.jsonl"
    with pytest.raises(SystemExit):
        rescore.main(cli_args(bundle, audit=audit))
    assert created == client.inputs == []
    if kind == "existing":
        assert audit.read_text() == "existing audit"


@pytest.mark.parametrize("via_symlink", [False, True])
def test_audit_allows_repository_external_paths(bundle, monkeypatch, tmp_path_factory, via_symlink):
    external = tmp_path_factory.mktemp("threeway_audit")
    audit = external / "audit.jsonl"
    if via_symlink:
        link = bundle["root"] / ".cache/external"
        link.symlink_to(external, target_is_directory=True)
        audit = link / "audit.jsonl"
    client, _, _ = install_client(monkeypatch, ['{"equivalent":true}', '{"equivalent":false}'])
    assert rescore.main(cli_args(bundle, [bundle["files"][0]], audit=audit)) == 0
    assert len(client.inputs) == 2
    assert len((external / "audit.jsonl").read_text().splitlines()) == 4


@pytest.mark.parametrize("factory", [GenerationCache, rescore.GradeCache])
@pytest.mark.parametrize("kind", ["direct", "relative", "symlink_into", "symlink_out", "root"])
def test_caches_reject_pytest_deletion_paths_before_reading(tmp_path, monkeypatch, factory, kind):
    deleted = tmp_path / ".pytest_tmp"
    deleted.mkdir()
    safe = tmp_path / ".cache/threeway"
    safe.mkdir(parents=True)
    target = deleted / "answers.jsonl"
    if kind == "relative":
        monkeypatch.chdir(tmp_path)
        file = Path(".cache/../.pytest_tmp/answers.jsonl")
    elif kind == "symlink_into":
        link = safe / "deleted"
        link.symlink_to(deleted, target_is_directory=True)
        file = link / "answers.jsonl"
    elif kind == "symlink_out":
        link = deleted / "safe"
        link.symlink_to(safe, target_is_directory=True)
        target = safe / "answers.jsonl"
        file = link / "answers.jsonl"
    else:
        file = deleted if kind == "root" else target
    target.write_text("existing private cache")
    with pytest.raises(ValueError, match="pytest가 지우는 폴더"):
        factory(file)
    assert target.read_text() == "existing private cache"


@pytest.mark.parametrize("option", ["--cache", "--grade-cache", "--audit-out"])
def test_rescore_rejects_pytest_paths_before_client_creation(bundle, monkeypatch, capsys, option):
    client, created, _ = install_client(monkeypatch, [])
    target = bundle["root"] / ".pytest_tmp/private.jsonl"
    args = cli_args(bundle)
    if option == "--audit-out":
        args.extend([option, str(target)])
    else:
        args[args.index(option) + 1] = str(target)
    with pytest.raises(SystemExit) as error:
        rescore.main(args)
    assert error.value.code == 2 and created == client.inputs == []
    assert "pytest가 지우는 폴더" in capsys.readouterr().err
    assert not target.exists() and not bundle["grade_cache"].exists()
    assert not any(graded(file).exists() for file in bundle["files"])


@pytest.mark.parametrize("kind", ["results", "custom_results", "generation", "sample", "audit"])
def test_grade_cache_path_restrictions(bundle, monkeypatch, kind):
    client, created, _ = install_client(monkeypatch, [])
    audit = None
    if kind == "results":
        bundle["grade_cache"] = bundle["root"] / "eval/results/grade.jsonl"
    elif kind == "custom_results":
        folder = bundle["root"] / "public_outputs"
        folder.mkdir()
        copied = folder / "result.json"
        copied.write_bytes(bundle["files"][0].read_bytes())
        bundle["files"] = [copied]
        bundle["grade_cache"] = folder / "grade.jsonl"
    elif kind in {"generation", "sample"}:
        bundle["grade_cache"] = bundle["cache" if kind == "generation" else "sample_file"]
    else:
        audit = bundle["grade_cache"]
    with pytest.raises(SystemExit):
        rescore.main(cli_args(bundle, audit=audit))
    assert created == client.inputs == []


def test_default_grade_cache_and_repeated_result_option(bundle, monkeypatch):
    client, _, _ = install_client(monkeypatch, ['{"equivalent":false}'] * 2)
    first, second = bundle["files"][:2]
    args = cli_args(bundle, [first], grade_cache=False) + ["--result", str(second), "--grader-timeout", "7"]
    assert rescore.main(args) == 0
    assert len(client.inputs) == 2
    assert (bundle["root"] / ".cache/threeway/grade_fixture-grader.jsonl").is_file()


@pytest.mark.parametrize("change", ["question", "right_answer", "answer", "model", "prompt", "options"])
def test_grade_cache_hash_covers_effective_inputs(tmp_path, monkeypatch, change):
    cache = rescore.GradeCache(tmp_path / "grade.jsonl")
    client = FakeClient(['{"equivalent":false}', '{"equivalent":true}'])
    item = {"question": "What is cold?", "right_answer": "frozen water"}
    kwargs = {"client": client, "model": "fixture-grader", "prompt": "Compare.", "cache": cache}
    rescore.grade_answer(item, "ice", **kwargs)
    rescore.grade_answer(item, "ice", **kwargs)
    answer = "ice"
    if change in {"question", "right_answer"}:
        item = {**item, change: "changed"}
    elif change == "answer":
        answer = "steam"
    elif change == "options":
        monkeypatch.setattr(rescore, "CureConfig", lambda: type("Config", (), {
            "judge": {"completion_options": {"max_tokens": 123}}})())
    else:
        kwargs[change] = "changed"
    assert rescore.grade_answer(item, answer, **kwargs)["equivalent"]
    assert len(client.inputs) == 2


def test_generation_cache_key_keeps_original_wire_format():
    item = {"id": "fixture.json:0", "question": "A question?"}
    prompt, passages, model, condition, k = "Answer.", ["A passage."], "fixture-generator", "gold", 3
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps({
        "question": item["question"], "passages": [{"number": 1, "text": passages[0]}]}, ensure_ascii=False)}]
    options = {**CureConfig().judge["completion_options"], "temperature": 0}
    prompt_hash = hashlib.sha256(json.dumps([messages, options], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    expected = hashlib.sha256(json.dumps([model, prompt_hash, condition, k, item["id"]]).encode()).hexdigest()
    assert generation_request(item, passages, condition=condition, k=k, model=model, prompt=prompt) == (
        expected, messages, options)


@pytest.mark.parametrize("mutation", ["scoring", "grader", "hash", "counts", "error_count", "bool_count",
    "extra_meta", "extra_count", "extra_generation", "original", "untouched", "demoted", "gate"])
def test_graded_schema_rejects_bad_metadata_transitions_and_source_fields(bundle, monkeypatch, mutation):
    install_client(monkeypatch, ['{"equivalent":true}', '{"equivalent":false}'])
    file = bundle["files"][0]
    rescore.main(cli_args(bundle, [file]))
    value = read_json(graded(file))
    if mutation == "scoring":
        value["meta"]["scoring"] = "other"
    elif mutation == "grader":
        value["meta"]["grader_model"] = value["meta"]["model"]
    elif mutation == "hash":
        value["meta"]["grader_prompt_hash"] = "private prompt"
    elif mutation == "counts":
        value["meta"]["regraded"]["rag"]["asked"] = 3
    elif mutation == "error_count":
        value["meta"]["regraded"]["rag"]["errors"] = 2
    elif mutation == "bool_count":
        value["meta"]["regraded"]["rag"]["flipped"] = True
    elif mutation == "extra_meta":
        value["meta"]["grader_response"] = "private response"
    elif mutation == "extra_count":
        value["meta"]["regraded"]["rag"]["answer"] = "private answer"
    elif mutation == "extra_generation":
        value["rows"][0]["rag"]["answer"] = "private answer"
    elif mutation == "original":
        value["rows"][0]["rag"]["classification_string"] = "private text"
    elif mutation == "untouched":
        value["rows"][2]["rag"]["classification"] = "correct"
    elif mutation == "demoted":
        value["rows"][1]["rag"]["classification"] = "wrong"
    else:
        value["rows"][0]["gates"]["nli"]["passage"]["classification"] = "wrong"
    with pytest.raises(ValueError):
        run_threeway.validate_result(value)


@pytest.mark.parametrize("record", [
    {"key": "0" * 64, "equivalent": True, "error": True},
    {"key": "0" * 64, "equivalent": 1, "error": False},
    {"key": "0" * 64, "equivalent": False, "error": "no"},
    {"key": "not-a-hash", "equivalent": False, "error": False},
    {"key": "0" * 64, "equivalent": False, "error": False, "answer": "private"}])
def test_grade_cache_schema_rejects_source_text_and_invalid_flags(tmp_path, record):
    file = tmp_path / "grades.jsonl"
    file.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError):
        rescore.GradeCache(file)


def test_cli_help_without_optional_model_libraries():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    code = ("import sys; sys.modules.update({n:None for n in ('torch','transformers','pyarrow')}); "
            "from eval.external.rescore_threeway import main; main(['--help'])")
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert process.returncode == 0, process.stderr
    assert "--grade-cache" in process.stdout and "--audit-out" in process.stdout


def test_grader_tags_preserve_default_and_other_grader_outputs(bundle, monkeypatch):
    file = bundle["files"][0]
    install_client(monkeypatch, ['{"equivalent":false}'] * 2)
    assert rescore.main(cli_args(bundle, [file])) == 0
    original = graded(file).read_bytes()
    client, _, _ = install_client(monkeypatch, ['{"equivalent":true}'] * 2)
    args = cli_args(bundle, [file]) + ["--tag", "alternate"]
    args[args.index("--grader-model") + 1] = "alternate-grader"
    assert rescore.main(args) == 0
    output = file.with_name(file.stem + "_graded_alternate.json")
    assert read_json(output)["meta"]["grader_model"] == "alternate-grader"
    assert len(client.inputs) == 2 and graded(file).read_bytes() == original
    with pytest.raises(SystemExit):
        rescore.main(args)
    args[-1] = "invalid/tag"
    with pytest.raises(SystemExit):
        rescore.main(args)


def test_hash_mismatch_with_unchanged_string_grade_fails_before_grading(bundle, monkeypatch):
    records = list(map(json.loads, bundle["cache"].read_text().splitlines()))
    for record in records:
        if record["answer"] == "steam":
            record["answer"] = "another wrong answer"
    bundle["cache"].write_text("".join(json.dumps(record) + "\n" for record in records))
    client, created, _ = install_client(monkeypatch, [])
    with pytest.raises(SystemExit):
        rescore.main(cli_args(bundle))
    assert created == client.inputs == []

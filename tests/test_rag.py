"""Small JSON fixtures exercise RAG adapters, metrics and safe output without Parquet/models."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from hallucination_cure import Claim, ConsensusVerifier, LanguageManager, Verdict
from eval.external import rag_adapters, run_rag, sample
from eval.external.metrics_rag import calculate_metrics, detection_metrics, random_baseline


def record(identifier="one", answer="Fire is hot. Ice is warm.", spans=None):
    return {"id": identifier, "task_type": "QA", "context": "Fire is hot.\nIce is cold.", "output": answer,
            "hallucination_labels": json.dumps(spans if spans is not None else [
                {"start": 13, "end": 24, "label_type": "Evident Conflict"}]),
            "hallucination_labels_processed": {"evident_conflict": 1, "baseless_info": 0}}


def fixture(tmp_path, rows, dataset="ragtruth", split="test"):
    folder = tmp_path / rag_adapters.RAG_DATASETS[dataset][0]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (split + ".json")).write_text(json.dumps(rows))
    return tmp_path


class FakeJudge:
    name = "fake"
    def __init__(self, verdicts):
        self.verdicts = iter(verdicts)
        self.model_calls, self.inputs = 0, []
    def judge(self, claim, evidences):
        self.model_calls += 1
        self.inputs.append((claim, evidences))
        verdict = next(self.verdicts)
        if isinstance(verdict, Exception): raise verdict
        return verdict, None, {"model_calls": 1, "reason_codes": ["candidate_bound_judgment"]}


def test_ragtruth_json_adapter_overlap_and_exclusive_end(tmp_path):
    root = fixture(tmp_path, [record()])
    row = rag_adapters.load_rows(root, "ragtruth", "test")[0]
    assert set(row) == {"id", "task", "context", "answer", "sentences", "answer_hallucinated"}
    assert [s["hallucinated"] for s in row["sentences"]] == [False, True]
    assert all(row["answer"][s["start"]:s["end"]] == s["text"] for s in row["sentences"])
    edge = record(answer="A. B.", spans=[{"start": 1, "end": 2}])
    assert [s["hallucinated"] for s in rag_adapters.adapt_record("ragtruth", edge)["sentences"]] == [True, False]
    assert not rag_adapters.adapt_record("ragtruth", record(spans=[]))["answer_hallucinated"]


@pytest.mark.parametrize("dataset,answer_key,context_key", [
    ("halueval_qa", "answer", "knowledge"), ("halueval_dialogue", "response", "knowledge"),
    ("halueval_summarization", "summary", "document")])
@pytest.mark.parametrize("label", ["yes", "no"])
def test_halueval_answer_only_labels(tmp_path, dataset, answer_key, context_key, label):
    root = fixture(tmp_path, [{answer_key: "Some answer. Another sentence.", context_key: "Document.",
                               "hallucination": label}], dataset, "data")
    row = rag_adapters.load_rows(root, dataset, "data")[0]
    assert row["answer_hallucinated"] is (label == "yes")
    assert all(s["hallucinated"] is None for s in row["sentences"])


def test_rag_sample_seed_order_checksums_and_no_source_text(tmp_path):
    root = fixture(tmp_path, [record(str(i)) for i in range(10)])
    saved = sample.make_sample(root, "ragtruth", "test", n=5)
    assert saved == sample.make_sample(root, "ragtruth", "test", n=5)
    file = tmp_path / "sample.json"; file.write_text(json.dumps(saved))
    assert sample.load_sample(file, root, "ragtruth", "test") == saved
    assert [r["id"] for r in rag_adapters.load_rows(root, "ragtruth", "test", saved["ids"])] == saved["ids"]
    assert "Fire" not in file.read_text() and str(root) not in file.read_text()
    fixture(root, [record("changed")])
    with pytest.raises(ValueError, match="checksums"): sample.load_sample(file, root, "ragtruth", "test")


@pytest.mark.parametrize("spans", ["not json", {}, [{"start": -1, "end": 2}],
    [{"start": 3, "end": 3}], [{"start": 1, "end": 999}]])
def test_bad_spans_rejected(spans):
    item = record(); item["hallucination_labels"] = spans
    with pytest.raises(ValueError): rag_adapters.adapt_record("ragtruth", item)


def test_claim_specific_context_cap_uses_bigram_similarity_and_stable_ties():
    selected = run_rag.select_context(["Unrelated apples.\nIce is cold.\nFire is hot."],
                                      Claim("Fire feels hot", "en"), 1, LanguageManager())
    assert [e.text for e in selected] == ["Fire is hot."]
    all_context = run_rag.select_context(["A. B. C."], Claim("zzz", "en"), 2, LanguageManager())
    assert len(all_context) == 2 and [e.text for e in all_context] == ["A.", "B."]


@pytest.mark.parametrize("verdicts,flags,answer", [
    ([Verdict.TRUE, Verdict.TRUE], [False, False], False),
    ([Verdict.TRUE, Verdict.FALSE], [False, True], True),
    ([Verdict.UNKNOWN, Verdict.TRUE], [True, False], True)])
def test_flags_merge_and_nonassertions(verdicts, flags, answer):
    item = rag_adapters.adapt_record("ragtruth", record(answer="Fire is hot. Ice is warm. Is this true?"))
    judge = FakeJudge(verdicts)
    rows = run_rag.evaluate_rows([item], method="nli", judge=judge)
    assert [s["flagged"] for s in rows[0]["sentences"]] == flags + [False]
    assert rows[0]["flagged"] is answer and judge.model_calls == 2
    assert rows[0]["sentences"][-1]["reason_codes"] == ["not_a_claim"]


def test_model_errors_become_unknown_and_continue(capsys):
    item = rag_adapters.adapt_record("ragtruth", record())
    rows = run_rag.evaluate_rows([item] * 100, method="nli",
                                 judge=FakeJudge([TimeoutError("SECRET /Users/private")] + [Verdict.TRUE] * 199))
    assert rows[0]["sentences"][0]["verdict"] == "UNKNOWN" and rows[0]["sentences"][0]["flagged"]
    assert rows[0]["sentences"][0]["model_error"]
    assert rows[-1]["sentences"][-1]["verdict"] == "TRUE"
    assert "processed=100" in capsys.readouterr().err and "SECRET" not in json.dumps(rows)


def metric_rows():
    def sentence(label, flag, assertive=True):
        return {"hallucinated": label, "flagged": flag, "assertive": assertive,
                "elapsed_seconds": 2., "model_calls": 1}
    return [
        {"answer_hallucinated": True, "flagged": True,
         "sentences": [sentence(True, True), sentence(True, False), sentence(False, True)]},
        {"answer_hallucinated": False, "flagged": True, "sentences": [sentence(False, True)]},
        {"answer_hallucinated": False, "flagged": False, "sentences": [sentence(False, False)]}]


def test_metrics_recall_false_alarm_reduction_and_normal_removal():
    metrics = calculate_metrics(metric_rows(), repeats=100)
    assert metrics["answer"]["recall"] == 1 and metrics["answer"]["precision"] == .5
    assert metrics["answer"]["false_alarm_rate"] == .5
    assert metrics["sentence"]["recall"] == .5 and metrics["sentence"]["precision"] == 1 / 3
    assert metrics["hallucination_reduction"] == .5
    assert metrics["normal_sentence_removal_rate"] == 2 / 3
    assert metrics["seconds_per_sentence"] == 2 and metrics["model_calls_per_sentence"] == 1
    assert metrics["bootstrap"]["unit"] == "answer"
    assert len(metrics["ci95"]["answer"]["recall"]) == 2
    assert metrics == calculate_metrics(metric_rows(), repeats=100)


def test_random_matched_count_deterministic_and_expectation():
    baseline = random_baseline(metric_rows())
    assert baseline == random_baseline(metric_rows())
    assert baseline["flagged_sentences"] == 3
    assert baseline["sentence_recall"]["mean"] == pytest.approx(3 / 5, abs=.04)
    assert baseline["hallucination_reduction"] == baseline["sentence_recall"]
    assert baseline["answer_recall"]["mean"] > baseline["sentence_recall"]["mean"]


def test_null_sentence_labels_empty_and_zero_denominators():
    rows = metric_rows()
    for row in rows:
        for s in row["sentences"]: s["hallucinated"] = None
    metrics = calculate_metrics(rows, repeats=10)
    assert metrics["sentence"] is None and metrics["hallucination_reduction"] is None
    assert metrics["random_baseline"]["sentence_recall"]["mean"] is None
    assert calculate_metrics([], repeats=10)["answer"]["recall"] is None
    assert detection_metrics([False], [False])["false_alarm_rate"] == 0
    assert detection_metrics([False], [False])["precision"] is None


def result_rows():
    item = rag_adapters.adapt_record("ragtruth", record())
    return run_rag.evaluate_rows([item], method="nli", judge=FakeJudge([Verdict.TRUE, Verdict.FALSE]))


def build_result():
    return run_rag.build_result(result_rows(), method="nli", model="fake", dataset="ragtruth", split="test",
                                sample={"n": 1, "seed": 13, "source_files": []})


def test_result_privacy_and_existing_output_preserved(tmp_path):
    result = build_result()
    output = tmp_path / "result.json"
    run_rag.write_result(result, output)
    text = output.read_text()
    for secret in ("Fire", "Ice", str(tmp_path), '"output":', '"context":', "judge_raw"):
        assert secret not in text
    assert json.loads(text)["rows"][0]["id"] == "one"
    with pytest.raises(FileExistsError): run_rag.write_result(result, output)
    assert output.read_text() == text


@pytest.mark.parametrize("location,field,value", [
    ("row", "text", "PRIVATE"), ("sentence", "context", "PRIVATE"),
    ("meta", "model", "/Users/private/model"), ("meta", "path", "relative/path"),
    ("metrics", "text", "PRIVATE"), ("metrics", "recall", "PRIVATE")])
def test_result_rejects_injected_source_fields_and_paths(location, field, value):
    result = build_result()
    target = {"row": result["rows"][0], "sentence": result["rows"][0]["sentences"][0],
              "meta": result["meta"], "metrics": result["metrics"]}[location]
    target[field] = value
    with pytest.raises(ValueError): run_rag.validate_result(result)


@pytest.mark.parametrize("method", ["llm-raw", "nli", "consensus"])
def test_rag_cli_all_methods_sample_prefix_filename_and_safe_output(tmp_path, monkeypatch, method):
    root = fixture(tmp_path / "datasets", [record(str(i)) for i in range(5)])
    saved = sample.make_sample(root, "ragtruth", "test", n=5)
    sample_file = tmp_path / "sample.json"; sample_file.write_text(json.dumps(saved))
    class Client:
        def complete(self, messages, **opts):
            # Consensus uses JSON; raw uses bare labels.
            return '{"label":"SUPPORTED"}' if method == "consensus" else "SUPPORTED"
    judge = FakeJudge([Verdict.TRUE] * 20)
    judge.name = "nli"
    monkeypatch.setattr(run_rag, "NLIJudge", lambda *a: judge)
    monkeypatch.setattr(run_rag, "create_llm_client", lambda *a: Client())
    monkeypatch.setattr(run_rag, "ROOT", tmp_path)
    args = ["--method", method, "--dataset", "ragtruth", "--split", "test", "--data-root", str(root),
            "--sample", str(sample_file), "--limit", "2", "--llm-base-url", "http://localhost/v1",
            "--llm-model", "tiny:1", "--nli-model-path", str(tmp_path)]
    assert run_rag.main(args) == 0
    model = tmp_path.name if method == "nli" else "tiny_1"
    file = tmp_path / f"eval/results/rag/{method}_{model}_ragtruth_test.json"
    result = json.loads(file.read_text())
    assert [r["id"] for r in result["rows"]] == saved["ids"][:2]
    assert result["meta"]["limited"] and "Fire" not in file.read_text() and str(root) not in file.read_text()


def test_parquet_optional_real_decoder(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa
    folder = tmp_path / rag_adapters.RAG_DATASETS["ragtruth"][0]
    folder.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([record()]), folder / "test-00000.parquet")
    assert rag_adapters.load_rows(tmp_path, "ragtruth", "test")[0]["answer_hallucinated"]


@pytest.mark.parametrize("module", ["eval.external.run_rag", "eval.external.sample", "eval.external.run_external"])
def test_cli_help_without_optional_dependencies(module):
    result = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--dataset" in result.stdout

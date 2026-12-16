import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from eval.baselines.core import decide
from eval.baselines.scorers import FakeScorer
from eval.external import adapters, run_external, sample
from eval.external.cure_source import MemoryEvidenceSource, make_cure, merge_verdicts
from eval.external.metrics import bootstrap_ci, calculate_metrics, grade, threshold_sweep

ROOT = Path(__file__).resolve().parents[1]


def jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
                    encoding="utf-8")
    return path


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "datasets"
    for dataset, split in (("fever", "valid"), ("vitaminc", "dev")):
        records = []
        for i, label in enumerate(("SUPPORTS", "REFUTES", "NOT ENOUGH INFO", "SUPPORTS")):
            evidence = "The sky is blue." if i != 2 else "  "
            records.append({"id" if dataset == "fever" else "unique_id": f"item:{i}",
                            "label": label, "claim": "The sky is blue.",
                            "evidence": [["title", 0, evidence]] if dataset == "fever" else evidence})
        jsonl(root / adapters.DATASETS[dataset][0] / (split + ".jsonl"), records)
    return root


def saved_sample(root, tmp_path, dataset="fever", split="valid", n=4):
    payload = sample.make_sample(root, dataset, split, n=n)
    file = tmp_path / "sample.json"
    file.write_text(json.dumps(payload), encoding="utf-8")
    return file, payload


def row(expect, actual, **extra):
    return {"expect": expect, "actual": actual, "elapsed_seconds": 0.2, **extra}


@pytest.mark.parametrize("dataset,split", [("fever", "valid"), ("vitaminc", "dev")])
def test_external_sampling_determinism_filter_order_and_hash(data_root, tmp_path, dataset, split):
    first = sample.make_sample(data_root, dataset, split, n=3)
    assert first == sample.make_sample(data_root, dataset, split, n=3)
    assert len(set(first["ids"])) == 3 and first["source_count"] == 4
    assert sum(first["label_distribution"].values()) == 3
    assert first["source_label_distribution"] == {"TRUE": 2, "FALSE": 1, "UNKNOWN": 1}
    assert all(len(source["sha256"]) == 64 and not Path(source["file"]).is_absolute()
               for source in first["source_files"])
    other = sample.make_sample(data_root, dataset, split, seed=14, n=3)
    assert other["ids"] != first["ids"]
    ids = list(reversed(first["ids"]))
    assert [item["id"] for item in adapters.load_rows(data_root, dataset, split, ids)] == ids
    assert adapters.load_rows(data_root, dataset, split, []) == []
    assert {item["expect"] for item in adapters.load_rows(data_root, dataset, split)} == {
        "TRUE", "FALSE", "UNKNOWN"}
    assert next(item for item in adapters.load_rows(data_root, dataset, split)
                if item["id"] == "item:2")["evidence"] == []
    with pytest.raises(ValueError, match="absent"):
        adapters.load_rows(data_root, dataset, split, ["missing"])
    with pytest.raises(ValueError, match="Duplicate"):
        adapters.load_rows(data_root, dataset, split, ["item:0", "item:0"])


@pytest.mark.parametrize("n", [0, -1, 5])
def test_external_sampling_rejects_invalid_size(data_root, n):
    with pytest.raises(ValueError):
        sample.make_sample(data_root, "fever", "valid", n=n)


def test_external_sample_identity_and_changed_bytes(data_root, tmp_path):
    file, payload = saved_sample(data_root, tmp_path)
    assert sample.load_sample(file, data_root, "fever", "valid") == payload
    with pytest.raises(ValueError, match="mismatch"):
        sample.load_sample(file, data_root, "vitaminc", "dev")
    source = adapters.dataset_files(data_root, "fever", "valid")[0]
    with source.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksums"):
        sample.load_sample(file, data_root, "fever", "valid")


def test_external_duplicate_population_rejected(data_root):
    file = adapters.dataset_files(data_root, "fever", "valid")[0]
    records = list(adapters.read_jsonl(file))
    jsonl(file, records + records[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        sample.make_sample(data_root, "fever", "valid", n=2)


@pytest.mark.parametrize("dataset", ["kornli", "klue_nli"])
def test_external_nli_adapters_from_fake_jsonl_only(tmp_path, monkeypatch, dataset):
    files = [jsonl(tmp_path / f"shard{i}.jsonl", [
        {"premise": "근거 -LRB- 그대로 -RRB-", "hypothesis": "주장", "label": label,
         "guid": f"guid:{i}:{label}"} for label in range(3)]) for i in range(2)]
    monkeypatch.setattr(adapters, "dataset_files", lambda *args: files)
    monkeypatch.setattr(adapters, "read_parquet", adapters.read_jsonl)
    rows = adapters.load_rows(tmp_path, dataset, "validation")
    assert [item["expect"] for item in rows] == ["TRUE", "UNKNOWN", "FALSE"] * 2
    assert all(item["lang"] == "ko" and item["claim"] == "주장"
               and item["evidence"] == ["근거 -LRB- 그대로 -RRB-"] for item in rows)
    ids = (["shard1.jsonl:2", "shard0.jsonl:0"] if dataset == "kornli"
           else ["guid:1:2", "guid:0:0"])
    assert [item["id"] for item in adapters.load_rows(tmp_path, dataset, "validation", ids)] == ids
    for blank in (None, "", "  "):
        assert adapters.adapt_record(dataset, {"premise": blank, "hypothesis": "주장",
                                               "label": 1, "guid": "empty"})["evidence"] == []


@pytest.mark.parametrize("dataset,label", [("fever", "INVALID"), ("vitaminc", 0),
                                           ("kornli", 3), ("klue_nli", True),
                                           ("kornli", "0")])
def test_external_unknown_labels_never_guessed(dataset, label):
    with pytest.raises(ValueError, match="label"):
        adapters.adapt_record(dataset, {"id": "id", "unique_id": "id", "guid": "id",
                                        "claim": "claim", "hypothesis": "claim", "label": label})


def test_external_fever_evidence_keeps_sentences_and_tokens():
    record = {"id": 123, "claim": "A -LRB- B -RRB-", "label": "SUPPORTS",
              "evidence": [["A", 0, "  sentence -LRB- B -RRB-  "], ["A", 1, None],
                           ["A", 2, ""], ["A", 3, "second sentence."]]}
    adapted = adapters.adapt_record("fever", record)
    assert adapted == {"id": "123", "lang": "en", "claim": record["claim"],
                       "evidence": ["  sentence -LRB- B -RRB-  ", "second sentence."], "expect": "TRUE"}
    for blank in ([], None, [["A", 1, " "]]):
        assert adapters.adapt_record("fever", {**record, "evidence": blank})["evidence"] == []
    with pytest.raises(ValueError, match="triples"):
        adapters.adapt_record("fever", {**record, "evidence": [["A", 1]]})


def test_external_parquet_stream_reader_with_fake_jsonl(tmp_path, monkeypatch):
    # No parquet fixture is created. This checks the optional streaming boundary with a mock;
    # real parquet decoding is intentionally outside the dependency-free suite.
    parquet = pytest.importorskip("pyarrow.parquet")
    file = jsonl(tmp_path / "fake.jsonl", [{"label": 0}, {"label": 1}])

    class Table:
        def __init__(self, path):
            assert path == file

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_batches(self, batch_size):
            assert batch_size == 1024
            yield SimpleNamespace(to_pylist=lambda: list(adapters.read_jsonl(file)))

    monkeypatch.setattr(parquet, "ParquetFile", Table)
    assert list(adapters.read_parquet(file)) == [{"label": 0}, {"label": 1}]


@pytest.mark.parametrize("verdicts,expected", [([], "UNKNOWN"), (["TRUE"], "TRUE"),
    (["TRUE", "TRUE"], "TRUE"), (["TRUE", "UNKNOWN"], "UNKNOWN"),
    (["UNKNOWN", "UNKNOWN"], "UNKNOWN"), (["TRUE", "FALSE"], "FALSE"),
    (["UNKNOWN", "FALSE", "TRUE"], "FALSE")])
def test_external_cure_merge(verdicts, expected):
    assert merge_verdicts(verdicts) == expected


def test_external_cure_integration_isolated_per_item_and_metadata(tmp_path):
    dataset = [{"id": "one", "lang": "en", "claim": "The sky is blue.",
                "evidence": ["The sky is blue."], "expect": "TRUE"},
               {"id": "two", "lang": "en", "claim": "The sky is blue.",
                "evidence": [], "expect": "UNKNOWN"},
               {"id": "three", "lang": "en", "claim": "The sky is blue. The grass is green.",
                "evidence": ["The sky is blue.", "The grass is green."], "expect": "TRUE"}]
    result = run_external.evaluate_rows(dataset, method="cure")
    assert [item["actual"] for item in result] == ["TRUE", "UNKNOWN", "TRUE"]
    assert [item["claim_count"] for item in result] == [1, 1, 2]
    assert all(0 <= item["index_seconds"] <= item["check_seconds"] <= item["elapsed_seconds"]
               for item in result)
    source = MemoryEvidenceSource(["The sky is blue."], "en")
    assert all(item.truth for item in source.entries())
    cure, timer = make_cure(dataset[0])
    claim = cure.check(dataset[0]["claim"], "en").claims[0].claim
    assert len(source.search(claim)) == 1 and source.search(claim, k=0) == []


def test_external_cure_calls_public_check_and_tracks_split_counts():
    calls = []

    def factory(item):
        def check(claim, lang):
            calls.append((claim, lang))
            return SimpleNamespace(claims=[SimpleNamespace(verdict=SimpleNamespace(value=value),
                                                           confidence=0.0)
                                           for value in ["TRUE", "UNKNOWN", "FALSE"]])
        return SimpleNamespace(check=check), SimpleNamespace(index_seconds=0.0)

    actual = run_external.evaluate_rows([{"id": "fake", "lang": "ko", "claim": "주장",
                                          "evidence": ["근거"], "expect": "FALSE"}],
                                        method="cure", cure_factory=factory)[0]
    assert calls == [("주장", "ko")] and actual["actual"] == "FALSE"
    assert actual["claim_count"] == 3 and actual["scores"]["claim_confidences"] == [0.0] * 3


@pytest.mark.parametrize("expect", ["TRUE", "FALSE", "UNKNOWN"])
@pytest.mark.parametrize("actual", ["TRUE", "FALSE", "UNKNOWN"])
def test_external_strict_grading(expect, actual):
    assert grade(expect, actual) == ("correct" if expect == actual else "withheld"
                                    if actual == "UNKNOWN" else "opposite")


def test_external_metrics_confusion_coverage_risk_and_ci():
    rows = [row("TRUE", "TRUE"), row("FALSE", "UNKNOWN"), row("UNKNOWN", "TRUE"),
            row("UNKNOWN", "UNKNOWN"), row("TRUE", "FALSE")]
    result = calculate_metrics(rows)
    assert result["outcomes"] == {"correct": 2, "withheld": 1, "opposite": 2}
    assert result["accuracy"] == 0.4 and result["coverage"] == 0.6
    assert result["risk"] == 2 / 3 and result["mean_seconds_per_item"] == 0.2
    assert result["mean_seconds_per_decided_item"] == pytest.approx(0.2)
    assert result["confusion_matrix"]["UNKNOWN"] == {"TRUE": 1, "FALSE": 0, "UNKNOWN": 1}
    assert sum(sum(group.values()) for group in result["confusion_matrix"].values()) == 5
    assert bootstrap_ci(rows) == bootstrap_ci(rows)
    assert bootstrap_ci(rows, seed=14) != bootstrap_ci(rows)
    assert result["ci95"]["iterations"] == 1000
    for metric in ("accuracy", "coverage", "risk"):
        ci = result["ci95"][metric]
        assert 0 <= ci["low"] <= ci["high"] <= 1
    all_unknown = calculate_metrics([row("UNKNOWN", "UNKNOWN")])
    assert all_unknown["accuracy"] == 1 and all_unknown["coverage"] == 0
    assert all_unknown["risk"] is None and all_unknown["ci95"]["risk"]["low"] is None
    assert all_unknown["ci95"]["risk"]["defined_resamples"] == 0
    assert calculate_metrics([])["accuracy"] is None


def test_external_baseline_maxima_sweep_and_no_inference_replay():
    pairs = []

    def score(premise, claim):
        pairs.append((premise, claim))
        return {"entail": 0.8 if premise == "first" else 0.05,
                "contra": 0.1 if premise == "first" else 0.9, "neutral": 0.1}

    dataset = [{"id": "full", "lang": "en", "claim": "claim", "evidence": ["first", "second"],
                "expect": "UNKNOWN"},
               {"id": "empty", "lang": "en", "claim": "claim", "evidence": [], "expect": "TRUE"}]
    rows = run_external.evaluate_rows(dataset, method="nli", scorer=FakeScorer(score))
    assert pairs == [("first", "claim"), ("second", "claim")]
    assert rows[0]["scores"]["s_true"] == 0.8 and rows[0]["scores"]["s_false"] == 0.9
    assert [item["actual"] for item in rows] == ["FALSE", "UNKNOWN"]
    sweep = threshold_sweep(rows)
    assert [entry["threshold"] for entry in sweep] == [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    assert sweep[0]["coverage"] == 0.5 and sweep[0]["risk"] == 1
    assert sweep[-1]["coverage"] == 0 and sweep[-1]["risk"] is None
    assert sweep[-1]["accuracy"] == 0.5  # UNKNOWN gold is a correct abstention.
    assert len(pairs) == 2
    at_zero = threshold_sweep(rows, [0])[0]
    assert at_zero["coverage"] == 0.5
    for threshold in [0.5, 0.8, 0.95]:
        expected = calculate_metrics([{**entry, "actual": decide(entry["scores"]["s_true"],
                                     entry["scores"]["s_false"], threshold)
                                     if entry["evidence_count"] else "UNKNOWN"} for entry in rows])
        assert threshold_sweep(rows, [threshold])[0] == {"threshold": threshold, **expected}


def test_external_minicheck_has_no_false_score():
    dataset = [{"id": "item", "lang": "ko", "claim": "주장", "evidence": ["근거", "추가"],
                "expect": "FALSE"}]
    result = run_external.evaluate_rows(dataset, method="minicheck",
                                        scorer=FakeScorer(lambda *args: {"support": 0.7}))
    assert result[0]["scores"]["s_false"] == 0 and result[0]["actual"] == "TRUE"
    assert all(entry["risk"] in (1, None) for entry in threshold_sweep(result))


@pytest.mark.parametrize("method", ["cure", "nli", "minicheck"])
def test_external_cli_result_privacy_limit_and_meta(data_root, tmp_path, monkeypatch, method):
    file, payload = saved_sample(data_root, tmp_path)
    checkpoint = tmp_path / "local-model"
    checkpoint.mkdir()
    calls = []

    def factory(*args):
        calls.append(args)
        return FakeScorer(lambda *args: {"entail": 0.7, "contra": 0.2, "neutral": 0.1}
                          if method == "nli" else {"support": 0.7})

    monkeypatch.setattr(run_external, "create_scorer", factory)
    output = tmp_path / "result.json"
    assert run_external.main(["--method", method, "--dataset", "fever", "--split", "valid",
                              "--data-root", str(data_root), "--sample", str(file),
                              "--model-path", str(checkpoint), "--device", "cpu", "--batch-size", "2",
                              "--limit", "3", "--threshold", "0.8", "--output", str(output)]) == 0
    serialized = output.read_text(encoding="utf-8")
    result = json.loads(serialized)
    assert [item["id"] for item in result["rows"]] == payload["ids"][:3]
    assert result["meta"]["n"] == 3 and result["meta"]["sample_n"] == 4
    assert result["meta"]["limited"] is True
    assert result["meta"]["sample_file"] == file.name
    assert all(value not in serialized for value in [str(data_root), str(checkpoint), str(Path.home()),
                                                    "The sky is blue."])
    run_external.validate_result(result)
    if method == "cure":
        assert not calls and not result["sweep"] and result["meta"]["threshold"] is None
        assert result["meta"]["claim_count_total"] == sum(item["claim_count"] for item in result["rows"])
    else:
        assert calls == [(method, checkpoint, "cpu", 2)]
        assert len(result["sweep"]) == 7 and result["meta"]["model"] == "local-model"
        assert result["meta"]["threshold"] == 0.8
        assert all(entry["ci95"]["iterations"] == 1000 for entry in result["sweep"])
        if method == "minicheck":
            assert any("항상 0" in item for item in result["meta"]["limitations"])


def test_external_cli_default_output_locations(data_root, tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "ROOT", tmp_path)
    monkeypatch.setattr(run_external, "ROOT", tmp_path)
    assert sample.main(["--dataset", "fever", "--split", "valid", "--data-root", str(data_root),
                        "--n", "2"]) == 0
    file = tmp_path / "eval/external/samples/fever_valid_seed13_n2.json"
    assert file.is_file()
    assert run_external.main(["--method", "cure", "--dataset", "fever", "--split", "valid",
                              "--data-root", str(data_root), "--sample", str(file)]) == 0
    assert (tmp_path / "eval/results/external/cure_fever_valid.json").is_file()


@pytest.mark.parametrize("options", [["--threshold", "nan"], ["--threshold", "-0.1"],
    ["--threshold", "1.1"], ["--batch-size", "0"], ["--limit", "0"],
    ["--name", "/Users/private/model"], ["--name", "~private"], ["--split", "../bad"]])
def test_external_cli_invalid_options_before_scorer(data_root, tmp_path, monkeypatch, options):
    file, _ = saved_sample(data_root, tmp_path)
    monkeypatch.setattr(run_external, "create_scorer", lambda *args: pytest.fail("No model construction"))
    with pytest.raises(SystemExit) as exc:
        run_external.main(["--method", "nli", "--model-path", str(tmp_path), "--dataset", "fever",
                           "--split", "valid", "--data-root", str(data_root), "--sample", str(file),
                           *options])
    assert exc.value.code == 2


@pytest.mark.parametrize("extra", [{"claim": "private"}, {"evidence": []},
                                   {"unexpected": 1}, {"scores": {"text": "private"}}])
def test_external_result_writer_rejects_source_fields(extra, tmp_path):
    with pytest.raises(ValueError):
        run_external.write_result({"rows": [{"id": "safe", **extra}]}, tmp_path / "result.json")
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("value", ["/Users/private/file", "/home/private", "~/model",
                                  "C:\\private\\model", float("nan")])
def test_external_result_writer_rejects_paths_and_nonfinite(value, tmp_path):
    with pytest.raises(ValueError):
        run_external.write_result({"rows": [], "meta": {"value": value}}, tmp_path / "result.json")


@pytest.mark.parametrize("body", [
    "from eval.external import adapters, sample, metrics, cure_source, run_external\n"
    "from eval.baselines.scorers import FakeScorer\n"
    "assert FakeScorer(lambda *a: {'support': 1}).score([('a','b')]) == [{'support': 1}]\n"
    "optional_error = ImportError\n"
    "try:\n list(adapters.read_parquet('unused.jsonl'))\n"
    "except RuntimeError: pass\nelse: raise AssertionError('pyarrow should be unavailable')",
    "import runpy\nsys.argv = ['sample.py', '--help']\n"
    "runpy.run_path('eval/external/sample.py', run_name='__main__')",
    "import runpy\nsys.argv = ['run_external.py', '--help']\n"
    "runpy.run_path('eval/external/run_external.py', run_name='__main__')",
])
def test_external_import_and_help_without_optional_dependencies(body):
    code = """import builtins, sys
original_import = builtins.__import__
optional_error = AssertionError
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers', 'pyarrow'}:
        raise optional_error('Optional dependency forbidden: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
""" + body
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            env={**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT),
                                 "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

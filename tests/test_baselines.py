import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.baselines import run_baselines
from eval.baselines.core import (Evidence, aggregate_scores, decide, evaluate_baseline,
                                 load_dataset, load_evidence, model_folder_name, score_row,
                                 threshold_sweep)
from eval.baselines.scorers import FakeScorer, minicheck_input, nli_label_indices
from eval.run_eval import evaluate

ROOT = Path(__file__).resolve().parents[1]


def probe(**overrides):
    return {"id": "probe", "lang": "en", "text": "claim", "expect": "TRUE",
            "rule_min": "exact", "category": "test", **overrides}


def nli(entail=0.0, contra=0.0):
    return {"entail": entail, "neutral": max(0.0, 1 - entail - contra), "contra": contra}


def static_cure(actual):
    result = SimpleNamespace(verdict=SimpleNamespace(value=actual), verifier="fake",
                             matched_id=None, matched_text=None, reasons=[])
    return SimpleNamespace(verifier=object(),
                           check=lambda text, lang: SimpleNamespace(claims=[result]))


@pytest.mark.parametrize("s_true,s_false,threshold,actual", [
    (0.9, 0.8, 0.5, "TRUE"), (0.6, 0.9, 0.5, "FALSE"),
    (0.49, 0.49, 0.5, "UNKNOWN"), (0.8, 0.8, 0.5, "TRUE"),
    (0.5, 0.1, 0.5, "TRUE"), (0.1, 0.5, 0.5, "FALSE"),
    (0.0, 0.0, 0.5, "UNKNOWN"), (0.8, 0.8, 0.9, "UNKNOWN"),
])
def test_decision(s_true, s_false, threshold, actual):
    assert decide(s_true, s_false, threshold) == actual


@pytest.mark.parametrize("model_type", ["nli", "minicheck"])
def test_support_for_false_evidence_is_false(model_type):
    evidence = [Evidence("true", "en", "true fact", True),
                Evidence("false", "en", "false fact", False)]
    values = [nli(0.2, 0.3), nli(0.95)] if model_type == "nli" else [
        {"support": 0.2}, {"support": 0.95}]
    scorer = FakeScorer({(item.text, "claim"): score for item, score in zip(evidence, values)})
    result = evaluate_baseline([probe()], evidence, scorer, model_type=model_type,
                               model_path="models/local-checkpoint")
    row = result["rows"][0]
    assert row["actual"] == "FALSE"
    assert row["s_true"] == 0.2 and row["s_false"] == 0.95
    assert row["true_evidence_id"] == "true" and row["false_evidence_id"] == "false"


def test_nli_maxima_include_true_evidence_contradictions():
    evidence = [Evidence("weak", "en", "weak fact", True),
                Evidence("strong", "en", "strong fact", True),
                Evidence("negative", "en", "false fact", False)]
    scores = [nli(0.7, 0.1), nli(0.05, 0.9), nli(0.8, 0.1)]
    maxima = aggregate_scores(evidence, scores, "nli")
    assert maxima == {"s_true": 0.7, "s_false": 0.9,
                      "true_evidence_id": "weak", "false_evidence_id": "strong"}
    assert decide(maxima["s_true"], maxima["s_false"]) == "FALSE"


def test_minicheck_ignores_true_evidence_contradictions():
    evidence = [Evidence("true", "en", "fact", True)]
    result = evaluate_baseline([probe()], evidence,
                               FakeScorer(lambda premise, claim: {"support": 0.1, "contra": 0.9}),
                               model_type="minicheck", model_path="models/minicheck")
    row = result["rows"][0]
    assert row["actual"] == "UNKNOWN" and row["s_false"] == 0
    assert row["false_evidence_id"] is None
    assert any("모순" in limitation for limitation in result["meta"]["limitations"])
    assert any("영어" in limitation for limitation in result["meta"]["limitations"])


@pytest.mark.parametrize("model_type", ["nli", "minicheck"])
def test_missing_true_evidence_and_zero_score_ties(model_type):
    evidence = [Evidence("first", "en", "a", False), Evidence("second", "en", "b", False)]
    zero = nli() if model_type == "nli" else {"support": 0.0}
    maxima = aggregate_scores(evidence, [zero, zero], model_type)
    assert maxima == {"s_true": 0.0, "s_false": 0.0,
                      "true_evidence_id": None, "false_evidence_id": "first"}


@pytest.mark.parametrize("lang,actual,fallback,premises", [
    ("en", "TRUE", False, ["English fact"]),
    ("ko", "FALSE", False, ["한국어 거짓"]),
    ("ja", "FALSE", True, ["English fact", "한국어 거짓"]),
])
def test_language_filter_and_fallback(lang, actual, fallback, premises):
    evidence = [Evidence("en_true", "en", "English fact", True),
                Evidence("ko_false", "ko", "한국어 거짓", False)]
    seen = []

    def score(premise, claim):
        seen.append(premise)
        return {"support": 0.8 if premise == "English fact" else 0.9}

    result = evaluate_baseline([probe(lang=lang)], evidence, FakeScorer(score),
                               model_type="minicheck", model_path="models/local")
    assert seen == premises
    assert result["rows"][0]["actual"] == actual
    assert result["rows"][0]["evidence_lang_fallback"] is fallback


def test_evidence_matches_cure_source(source):
    actual = [(item.id, item.lang, item.text, item.truth)
              for item in load_evidence(ROOT / "knowledge/base")]
    expected = [(item.id, item.meta["lang"], item.text, item.truth) for item in source.entries()]
    assert actual == expected
    assert {item[1] for item in actual} == {"ko", "en"}


@pytest.mark.parametrize("dataset_name,size", [("probe_v1", 36), ("probe_v2", 31)])
def test_score_row_matches_real_cure_for_all_67_probes(cure, dataset_name, size):
    dataset = load_dataset(ROOT / f"eval/datasets/{dataset_name}.jsonl")
    reference = evaluate(cure, dataset)
    assert len(reference["rows"]) == size
    for row, graded in zip(dataset, reference["rows"]):
        assert score_row(row, graded["actual"]) == {
            "outcome": graded["outcome"], "passed": graded["passed"]}


@pytest.mark.parametrize("dataset_name", ["probe_v1", "probe_v2"])
@pytest.mark.parametrize("actual", ["TRUE", "FALSE", "UNKNOWN"])
def test_score_row_matches_evaluator_for_every_verdict(dataset_name, actual):
    dataset = load_dataset(ROOT / f"eval/datasets/{dataset_name}.jsonl")
    reference = evaluate(static_cure(actual), dataset)
    for row, graded in zip(dataset, reference["rows"]):
        assert score_row(row, actual) == {"outcome": graded["outcome"], "passed": graded["passed"]}


@pytest.mark.parametrize("row,actual,outcome,passed", [
    (probe(expect="FALSE", accept=["FALSE", "TRUE"]), "TRUE", "correct", True),
    (probe(accept=["TRUE"]), "UNKNOWN", "opposite", False),
    (probe(accept=["TRUE", "UNKNOWN"]), "UNKNOWN", "withheld", True),
    (probe(expect="UNKNOWN", accept=["UNKNOWN", "TRUE"]), "TRUE", "correct", True),
    (probe(rule_min="safe"), "UNKNOWN", "withheld", True),
    (probe(), "UNKNOWN", "withheld", False),
])
def test_accept_authority_and_exact_safe_semantics(row, actual, outcome, passed):
    reference = evaluate(static_cure(actual), [row])["rows"][0]
    expected = {"outcome": outcome, "passed": passed}
    assert score_row(row, actual) == expected
    assert {key: reference[key] for key in expected} == expected


@pytest.mark.parametrize("accept", [None, [], "TRUE", ["INVALID"], [[]], ["FALSE"]])
def test_invalid_accept_rejected_like_evaluator(accept):
    row = probe(accept=accept)
    with pytest.raises(ValueError, match="Invalid accept"):
        score_row(row, "TRUE")
    with pytest.raises(ValueError, match="Invalid accept"):
        evaluate(static_cure("TRUE"), [row])


def test_sweep_replays_cached_scores_with_coverage_and_risk():
    rows = [probe(s_true=0.8, s_false=0.1, accept=None),
            probe(s_true=0.1, s_false=0.7, rule_min="safe", accept=None),
            probe(expect="FALSE", s_true=0.1, s_false=0.1, rule_min="safe", accept=None),
            probe(expect="UNKNOWN", accept=["UNKNOWN"], s_true=0.6, s_false=0.1)]
    sweep = threshold_sweep(json.loads(json.dumps(rows)))
    assert [row["threshold"] for row in sweep] == [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    assert sweep[0] == {"threshold": 0.5, "correct": 1, "withheld": 1, "opposite": 2,
                        "coverage": 0.75, "risk": 2 / 3}
    assert sweep[3] == {"threshold": 0.8, "correct": 2, "withheld": 2, "opposite": 0,
                        "coverage": 0.25, "risk": 0.0}
    assert sweep[4] == {"threshold": 0.9, "correct": 1, "withheld": 3, "opposite": 0,
                        "coverage": 0.0, "risk": None}


def test_sweep_risk_excludes_unaccepted_abstentions():
    rows = [probe(accept=["TRUE"], s_true=0.1, s_false=0.2)]
    row = threshold_sweep(rows)[0]
    assert row["opposite"] == 1 and row["coverage"] == 0 and row["risk"] is None
    assert all(row["risk"] is None for row in threshold_sweep([]))


@pytest.mark.parametrize("labels,expected", [
    ({0: "CONTRADICTION", 1: "Neutral", 2: "entailment"},
     {"entail": 2, "neutral": 1, "contra": 0}),
    ({0: "Entailment", 1: "contradiction", 2: "NEUTRAL"},
     {"entail": 0, "neutral": 2, "contra": 1}),
    ({"0": "entail", "1": "neutral", "2": "contra"},
     {"entail": 0, "neutral": 1, "contra": 2}),
])
def test_nli_label_order_is_checkpoint_specific(labels, expected):
    assert nli_label_indices(labels) == expected


@pytest.mark.parametrize("labels", [
    {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
    {0: "entailment", 1: "neutral"},
    {0: "entailment", 1: "entailment", 2: "contradiction"},
    {1: "entailment", 2: "neutral", 3: "contradiction"}, None,
])
def test_unmappable_nli_labels_fail(labels):
    with pytest.raises(ValueError, match="config.id2label"):
        nli_label_indices(labels)


def test_minicheck_reference_input_format():
    assert minicheck_input("evidence", "claim", "</s>") == "predict: evidence</s>claim"
    assert minicheck_input("근거", "주장", "EOS") == "predict: 근거EOS주장"
    with pytest.raises(ValueError, match="eos_token"):
        minicheck_input("evidence", "claim", None)


@pytest.mark.parametrize("model_type", ["nli", "minicheck"])
@pytest.mark.parametrize("dataset_name,size", [("probe_v1", 36), ("probe_v2", 31)])
def test_cli_fake_scorer_json_summary_and_cached_sweep(tmp_path, monkeypatch, capsys,
                                                      model_type, dataset_name, size):
    checkpoint = tmp_path / "local-checkpoint"
    checkpoint.mkdir()
    calls = []

    class CountingFake(FakeScorer):
        def score(self, pairs):
            calls.append(pairs)
            return super().score(pairs)

    scorer = CountingFake(lambda premise, claim: nli(0.1, 0.2) if model_type == "nli"
                         else {"support": 0.1})
    factory_calls = []

    def factory(*args):
        factory_calls.append(args)
        return scorer

    monkeypatch.setattr(run_baselines, "create_scorer", factory)
    monkeypatch.setattr(run_baselines, "ROOT", tmp_path)
    assert run_baselines.main([
        "--model-type", model_type, "--model-path", str(checkpoint),
        "--dataset", str(ROOT / f"eval/datasets/{dataset_name}.jsonl"),
        "--kb", str(ROOT / "knowledge/base")]) == 0
    output = tmp_path / f"eval/results/baselines/local-checkpoint_{dataset_name}.json"
    serialized = output.read_text(encoding="utf-8")
    result = json.loads(serialized)
    assert len(result["rows"]) == len(calls) == size
    assert factory_calls == [(model_type, checkpoint, None, 32)]
    assert result["meta"]["model_path"] == result["meta"]["name"] == "local-checkpoint"
    assert result["meta"]["torch_version"] is result["meta"]["transformers_version"] is None
    assert result["meta"]["evidence_count"] == len(load_evidence(ROOT / "knowledge/base"))
    assert result["sweep"] == threshold_sweep(result["rows"])
    assert len(calls) == size  # Replay never calls the scorer.
    assert sum(result["totals"].values()) == size
    for counts in (result["by_lang"], result["categories"]):
        assert {key: sum(group[key] for group in counts.values()) for key in result["totals"]} == result["totals"]
    required = {"id", "lang", "text", "expect", "accept", "category", "actual", "outcome",
                "passed", "s_true", "s_false", "true_evidence_id", "false_evidence_id",
                "evidence_lang_fallback"}
    assert all(required <= row.keys() for row in result["rows"])
    if dataset_name == "probe_v2":
        japanese = next(row for row in result["rows"] if row["lang"] == "ja")
        assert japanese["evidence_lang_fallback"] is True
    assert "/Users/" not in serialized and str(tmp_path) not in serialized
    assert str(ROOT) not in serialized and str(Path.home()) not in serialized

    def check_values(value):
        if isinstance(value, dict):
            for item in value.values():
                check_values(item)
        elif isinstance(value, list):
            for item in value:
                check_values(item)
        elif isinstance(value, str):
            assert not Path(value).is_absolute()

    check_values(result)
    stdout = capsys.readouterr().out
    assert "TOTAL\t" in stdout and "lang:ko\t" in stdout and "lang:en\t" in stdout
    assert "threshold\tcorrect\twithheld\topposite\tcoverage\trisk" in stdout
    assert "null" in stdout


def test_cli_explicit_options_and_output(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    output = tmp_path / "chosen.json"
    seen = []

    def factory(*args):
        seen.append(args)
        return FakeScorer(lambda premise, claim: nli(0.6, 0.1))

    monkeypatch.setattr(run_baselines, "create_scorer", factory)
    assert run_baselines.main([
        "--model-type", "nli", "--model-path", str(checkpoint),
        "--dataset", str(ROOT / "eval/datasets/probe_v1.jsonl"), "--kb", "knowledge/base",
        "--threshold", "0.9", "--device", "cpu", "--batch-size", "7",
        "--name", "비교 모델", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["meta"]["name"] == "비교 모델" and result["meta"]["threshold"] == 0.9
    assert seen == [("nli", checkpoint, "cpu", 7)]
    assert all(row["actual"] == "UNKNOWN" for row in result["rows"])


@pytest.mark.parametrize("options", [
    ["--threshold", "nan"], ["--threshold", "-0.1"], ["--threshold", "1.1"],
    ["--batch-size", "0"], ["--name", "/Users/private/model"],
    ["--name", "C:\\private\\model"], ["--name", ".."],
])
def test_cli_rejects_invalid_options_before_model_creation(tmp_path, monkeypatch, options):
    def forbidden(*args):
        pytest.fail("Invalid options must be rejected before constructing a scorer")

    monkeypatch.setattr(run_baselines, "create_scorer", forbidden)
    with pytest.raises(SystemExit) as exc:
        run_baselines.main(["--model-type", "nli", "--model-path", str(tmp_path),
                            "--dataset", "eval/datasets/probe_v1.jsonl", "--kb", "knowledge/base",
                            *options])
    assert exc.value.code == 2


def test_cli_requires_existing_local_model_directory(monkeypatch):
    monkeypatch.setattr(run_baselines, "create_scorer", lambda *args: pytest.fail("Must stay local"))
    with pytest.raises(SystemExit) as exc:
        run_baselines.main(["--model-type", "nli", "--model-path", "missing-organization/model",
                            "--dataset", "eval/datasets/probe_v1.jsonl", "--kb", "knowledge/base"])
    assert exc.value.code == 2


def test_model_folder_name_normalizes_dot_paths_without_exposing_parents():
    assert model_folder_name(".") == ROOT.name
    assert model_folder_name("..") == ROOT.parent.name
    assert model_folder_name(ROOT / "models/local-checkpoint") == "local-checkpoint"


@pytest.mark.parametrize("body", [
    "from eval.baselines import core, scorers, run_baselines\n"
    "assert scorers.FakeScorer({('fact', 'claim'): {'support': 0.9}}).score([('fact', 'claim')]) == [{'support': 0.9}]",
    "import runpy\nsys.argv = ['run_baselines.py', '--help']\n"
    "runpy.run_path('eval/baselines/run_baselines.py', run_name='__main__')",
])
def test_modules_and_cli_help_without_model_dependencies(body):
    code = """import builtins, sys
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers'}:
        raise AssertionError('Model dependency imported eagerly: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
""" + body
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("scores", [[{"support": float("nan")}], [{"support": 1.1}], []])
def test_invalid_scorer_outputs_fail(scores):
    with pytest.raises(ValueError):
        aggregate_scores([Evidence("id", "en", "fact", True)], scores, "minicheck")


def test_empty_and_duplicate_evidence_pools_rejected(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        load_evidence(tmp_path)
    duplicate = {"id": "same", "statement": {"en": "fact"}}
    (tmp_path / "facts.json").write_text(json.dumps({"data": [duplicate], "negatives": [duplicate]}))
    with pytest.raises(ValueError, match="Duplicate"):
        load_evidence(tmp_path)

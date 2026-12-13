import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eval.baselines import core, run_baselines
from eval.baselines.core import Evidence, evaluate_baseline, threshold_sweep
from eval.baselines.retrieval import character_ngrams, jaccard_similarity, retrieve_evidence
from eval.baselines.scorers import FakeScorer

ROOT = Path(__file__).resolve().parents[1]


def probe(**overrides):
    return {"id": "probe", "lang": "en", "text": "abcd", "expect": "TRUE",
            "rule_min": "exact", "category": "retrieval", **overrides}


@pytest.mark.parametrize("text,expected", [
    ("불은 뜨겁다", {"불은", "은뜨", "뜨겁", "겁다"}),
    (" C A T\tS\n", {"ca", "at", "ts"}),
    ("水 は 冷 た い", {"水は", "は冷", "冷た", "たい"}),
    ("가", {"가"}), (" Ａ ", {"a"}), ("水", {"水"}),
    ("", set()), (" \t\n\u3000", set()),
    ("aaaa", {"aa"}), ("A!", {"a!"}),
    ("가 나", {"가나"}), ("ｶﾀｶﾅ", {"カタ", "タカ", "カナ"}),
])
def test_character_ngrams_normalization_and_sets(text, expected):
    assert character_ngrams(text) == expected


@pytest.mark.parametrize("left,right,expected", [
    ("불은 뜨겁다", "불은 차갑다", 1 / 7),
    ("가 나 다", "나다라", 1 / 3),
    ("Cat", "CATS", 2 / 3),
    ("水は冷たい", "水は温かい", 1 / 7),
    ("a", "a", 1.0), ("가", "나", 0.0), ("가", "가나", 0.0),
    ("aaaa", "aa", 1.0),
    ("Ａ Ｂ Ｃ", "abc", 1.0), ("𝐀𝐁𝐂", "abc", 1.0),
    ("Straße", "STRASSE", 1.0), ("℉", "°f", 1.0),
    ("불은\u3000뜨겁다", "불은 뜨겁다", 1.0),
    ("ǰ", "j\u030c", 1.0), ("ｶﾀｶﾅ", "カタカナ", 1.0),
    ("ab", "xy", 0.0), ("", "", 0.0), (" \t", "ab", 0.0),
])
def test_jaccard_similarity_is_language_independent(left, right, expected):
    assert jaccard_similarity(left, right) == pytest.approx(expected)
    assert jaccard_similarity(right, left) == pytest.approx(expected)


@pytest.mark.parametrize("top_k,ids", [
    (1, ["false-exact"]), (2, ["false-exact", "false-near"]),
    (3, ["false-exact", "false-near", "true-near"]),
    (20, ["false-exact", "false-near", "true-near"]),
])
def test_top_k_ranks_true_and_false_evidence_together(top_k, ids):
    evidence = [Evidence("true-near", "en", "abce", True),
                Evidence("zero", "en", "wxyz", True),
                Evidence("false-near", "en", "abc", False),
                Evidence("false-exact", "en", "abcd", False)]
    retrieved = retrieve_evidence(evidence, "abcd", retrieval="lexical", top_k=top_k)
    assert [item.id for item, _ in retrieved] == ids
    assert [similarity for _, similarity in retrieved] == pytest.approx([1, 2 / 3, 0.5][:len(ids)])


def test_equal_similarities_use_id_order_for_every_input_permutation():
    evidence = [Evidence("z", "en", "abcd", True),
                Evidence("b", "en", "abcd", False),
                Evidence("a", "en", "abcd", True)]
    for permutation in itertools.permutations(evidence):
        retrieved = retrieve_evidence(permutation, "abcd", retrieval="lexical", top_k=2)
        assert [(item.id, similarity) for item, similarity in retrieved] == [("a", 1), ("b", 1)]


@pytest.mark.parametrize("claim", ["abcd", "a", "", " \t"])
def test_zero_similarities_are_excluded_even_with_large_top_k(claim):
    evidence = [Evidence("zero", "en", "wxyz", True),
                Evidence("blank", "en", " \t", False)]
    assert retrieve_evidence(evidence, claim, retrieval="lexical", top_k=100) == []
    assert retrieve_evidence([], claim, retrieval="lexical") == []


@pytest.mark.parametrize("model_type", ["nli", "minicheck"])
@pytest.mark.parametrize("threshold", [0, 0.5, 1])
def test_empty_retrieval_is_unknown_without_calling_scorer(model_type, threshold):
    class ForbiddenScorer:
        def score(self, pairs):
            pytest.fail("An empty retrieval must not invoke the scorer")

    result = evaluate_baseline(
        [probe(expect="UNKNOWN")], [Evidence("unrelated", "en", "wxyz", True)],
        ForbiddenScorer(), model_type=model_type, model_path="models/local",
        retrieval="lexical", threshold=threshold)
    row = result["rows"][0]
    assert row["retrieved"] == [] and row["actual"] == "UNKNOWN" and row["passed"]
    assert row["s_true"] == row["s_false"] == 0
    assert row["true_evidence_id"] is row["false_evidence_id"] is None
    assert result["meta"]["retrieval"] == "lexical" and result["meta"]["top_k"] == 1
    for sweep in threshold_sweep(json.loads(json.dumps(result["rows"])), (0, 0.5, 1)):
        assert sweep["correct"] == 1 and sweep["coverage"] == 0 and sweep["risk"] is None


@pytest.mark.parametrize("model_type,truth,score,s_true,s_false,actual", [
    ("nli", True, {"entail": 0.8, "neutral": 0.1, "contra": 0.1}, 0.8, 0.1, "TRUE"),
    ("nli", True, {"entail": 0.1, "neutral": 0.0, "contra": 0.9}, 0.1, 0.9, "FALSE"),
    ("nli", False, {"entail": 0.8, "neutral": 0.1, "contra": 0.1}, 0.0, 0.8, "FALSE"),
    ("nli", False, {"entail": 0.1, "neutral": 0.0, "contra": 0.9}, 0.0, 0.1, "UNKNOWN"),
    ("minicheck", True, {"support": 0.8}, 0.8, 0.0, "TRUE"),
    ("minicheck", False, {"support": 0.8}, 0.0, 0.8, "FALSE"),
])
def test_only_one_polarity_retrieved(model_type, truth, score, s_true, s_false, actual):
    evidence = [Evidence("unselected", "en", "wxyz", not truth),
                Evidence("selected", "en", "abcd", truth)]
    result = evaluate_baseline([probe()], evidence, FakeScorer({("abcd", "abcd"): score}),
                               model_type=model_type, model_path="models/local", retrieval="lexical")
    row = result["rows"][0]
    assert row["retrieved"] == [{"id": "selected", "similarity": 1.0}]
    assert (row["s_true"], row["s_false"], row["actual"]) == (s_true, s_false, actual)
    assert row["true_evidence_id"] == ("selected" if truth else None)
    assert row["false_evidence_id"] == ("selected" if model_type == "nli" or not truth else None)


@pytest.mark.parametrize("model_type", ["nli", "minicheck"])
def test_scorer_receives_only_ranked_selected_pairs(model_type):
    evidence = [Evidence("near", "en", "abc", False),
                Evidence("unrelated", "en", "wxyz", True),
                Evidence("other-language", "ko", "abcd", False),
                Evidence("exact", "en", "abcd", True),
                Evidence("below-cutoff", "en", "abce", True)]
    score = {"entail": 0.8, "neutral": 0.1, "contra": 0.1} if model_type == "nli" else {"support": 0.8}
    calls = []

    class RecordingScorer(FakeScorer):
        def score(self, pairs):
            calls.append(pairs)
            return super().score(pairs)

    scorer = RecordingScorer({("abcd", "abcd"): score, ("abc", "abcd"): score})
    result = evaluate_baseline([probe()], evidence, scorer, model_type=model_type,
                               model_path="models/local", retrieval="lexical", top_k=2)
    assert calls == [[("abcd", "abcd"), ("abc", "abcd")]]
    assert result["rows"][0]["retrieved"] == [
        {"id": "exact", "similarity": 1.0}, {"id": "near", "similarity": 2 / 3}]


@pytest.mark.parametrize("lang,evidence_id,actual,fallback", [
    ("en", "en-near", "TRUE", False),
    ("ko", "ko-exact", "FALSE", False),
    ("ja", "ko-exact", "FALSE", True),
])
def test_lexical_preserves_language_selection_and_full_pool_fallback(lang, evidence_id, actual, fallback):
    evidence = [Evidence("en-near", "en", "abc", True),
                Evidence("ko-exact", "ko", "abcd", False)]
    result = evaluate_baseline([probe(lang=lang)], evidence,
                               FakeScorer(lambda premise, claim: {"support": 0.9}),
                               model_type="minicheck", model_path="models/local", retrieval="lexical")
    row = result["rows"][0]
    assert row["actual"] == actual and row["evidence_lang_fallback"] is fallback
    assert [item["id"] for item in row["retrieved"]] == [evidence_id]


def test_unrelated_nli_contradiction_is_removed_before_scoring():
    claim = "불은 뜨겁다"
    evidence = [Evidence("fire", "ko", claim, True),
                Evidence("ice", "ko", "얼음은 차갑다", True)]
    scorer = FakeScorer({
        (claim, claim): {"entail": 0.9, "neutral": 0.05, "contra": 0.05},
        ("얼음은 차갑다", claim): {"entail": 0.01, "neutral": 0.02, "contra": 0.97}})
    options = {"model_type": "nli", "model_path": "models/local"}
    all_result = evaluate_baseline([probe(lang="ko", text=claim)], evidence, scorer, **options)
    lexical = evaluate_baseline([probe(lang="ko", text=claim)], evidence, scorer,
                                retrieval="lexical", **options)
    assert all_result["rows"][0]["actual"] == "FALSE"
    assert lexical["rows"][0]["actual"] == "TRUE"
    assert lexical["rows"][0]["retrieved"] == [{"id": "fire", "similarity": 1.0}]


@pytest.mark.parametrize("top_k", [0, 1, 3])
def test_all_keeps_input_order_zero_similarity_and_ignores_top_k(top_k):
    evidence = [Evidence("z", "en", "wxyz", True),
                Evidence("b", "en", "abcd", False),
                Evidence("a", "en", "abc", True)]
    seen = []

    def score(premise, claim):
        seen.append((premise, claim))
        return {"support": 0.9}

    options = {"model_type": "minicheck", "model_path": "models/local"}
    default = evaluate_baseline([probe()], evidence, FakeScorer(score), **options)
    result = evaluate_baseline([probe()], evidence, FakeScorer(score), retrieval="all", top_k=top_k,
                               **options)
    assert seen == [(item.text, "abcd") for item in evidence] * 2
    assert result["rows"] == default["rows"] and result["sweep"] == default["sweep"]
    assert default["meta"]["retrieval"] == "all" and default["meta"]["top_k"] == 1
    row = result["rows"][0]
    assert row["actual"] == "TRUE" and row["true_evidence_id"] == "z"
    assert row["false_evidence_id"] == "b"
    assert row["retrieved"] == [{"id": "z", "similarity": 0}, {"id": "b", "similarity": 1},
                                 {"id": "a", "similarity": 2 / 3}]


def test_sweep_uses_serialized_scores_without_retrieval_or_scoring(monkeypatch):
    scorer = FakeScorer(lambda premise, claim: {"support": 0.8})
    result = evaluate_baseline([probe(), probe(id="empty", text="wxyz", expect="UNKNOWN")],
                               [Evidence("match", "en", "abcd", True)], scorer,
                               model_type="minicheck", model_path="models/local", retrieval="lexical")
    rows = json.loads(json.dumps(result["rows"]))

    def forbidden(*args, **kwargs):
        pytest.fail("Cached sweeps must not retrieve or score again")

    monkeypatch.setattr(core, "retrieve_evidence", forbidden)
    monkeypatch.setattr(scorer, "score", forbidden)
    assert threshold_sweep(rows) == result["sweep"]
    sweep = threshold_sweep(rows, (0, 0.5, 0.9))
    assert [row["correct"] for row in sweep] == [2, 2, 1]
    assert [row["withheld"] for row in sweep] == [0, 0, 1]
    assert [row["coverage"] for row in sweep] == [0.5, 0.5, 0]
    assert [row["risk"] for row in sweep] == [0, 0, None]


@pytest.fixture
def cli_inputs(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    dataset = tmp_path / "probes.jsonl"
    dataset.write_text(json.dumps(probe()) + "\n", encoding="utf-8")
    kb = tmp_path / "facts.json"
    kb.write_text(json.dumps({"data": [{"id": "near", "statement": {"en": "abc"}}],
                              "negatives": [{"id": "exact", "statement": {"en": "abcd"}}]}),
                  encoding="utf-8")
    monkeypatch.setattr(run_baselines, "ROOT", tmp_path)
    return ["--model-type", "minicheck", "--model-path", str(checkpoint),
            "--dataset", str(dataset), "--kb", str(kb)]


@pytest.mark.parametrize("options,mode,top_k,suffix", [
    ([], "all", 1, ""),
    (["--retrieval", "all", "--top-k", "3"], "all", 3, ""),
    (["--retrieval", "lexical"], "lexical", 1, "_lexical-k1"),
    (["--retrieval", "lexical", "--top-k", "2"], "lexical", 2, "_lexical-k2"),
])
@pytest.mark.parametrize("name", [None, "비교"])
def test_cli_filenames_metadata_and_ranked_json(cli_inputs, tmp_path, monkeypatch,
                                               options, mode, top_k, suffix, name):
    monkeypatch.setattr(run_baselines, "create_scorer",
                        lambda *args: FakeScorer(lambda premise, claim: {"support": 0.8}))
    named = ["--name", name] if name else []
    assert run_baselines.main(cli_inputs + options + named) == 0
    output = tmp_path / f"eval/results/baselines/{name or 'checkpoint'}{suffix}_probes.json"
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["meta"]["retrieval"] == mode and result["meta"]["top_k"] == top_k
    expected = ([{"id": "near", "similarity": 2 / 3}, {"id": "exact", "similarity": 1}]
                if mode == "all" else
                [{"id": "exact", "similarity": 1}, {"id": "near", "similarity": 2 / 3}][:top_k])
    assert result["rows"][0]["retrieved"] == expected
    assert result["sweep"] == threshold_sweep(result["rows"])
    assert list(output.parent.iterdir()) == [output]


def test_lexical_cli_honors_explicit_output(cli_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(run_baselines, "create_scorer",
                        lambda *args: FakeScorer(lambda premise, claim: {"support": 0.8}))
    output = tmp_path / "custom" / "chosen.json"
    assert run_baselines.main(cli_inputs + ["--retrieval", "lexical", "--top-k", "2",
                                           "--output", str(output)]) == 0
    assert json.loads(output.read_text())["meta"]["retrieval"] == "lexical"
    assert not (tmp_path / "eval/results").exists()


@pytest.mark.parametrize("options", [
    ["--retrieval", "unknown"], ["--retrieval", "lexical", "--top-k", "0"],
    ["--retrieval", "lexical", "--top-k", "-1"],
    ["--retrieval", "lexical", "--top-k", "1.5"],
])
def test_invalid_retrieval_cli_options_fail_before_model_creation(cli_inputs, monkeypatch, options):
    monkeypatch.setattr(run_baselines, "create_scorer", lambda *args: pytest.fail("Must validate first"))
    with pytest.raises(SystemExit) as exc:
        run_baselines.main(cli_inputs + options)
    assert exc.value.code == 2


@pytest.mark.parametrize("retrieval,top_k", [
    ("other", 1), ("lexical", 0), ("lexical", -1), ("lexical", 1.5), ("lexical", True),
])
def test_invalid_retrieval_api_options_fail_even_for_empty_dataset(retrieval, top_k):
    with pytest.raises(ValueError, match="retrieval|top_k"):
        evaluate_baseline([], [Evidence("match", "en", "abcd", True)], FakeScorer({}),
                          model_type="minicheck", model_path="models/local",
                          retrieval=retrieval, top_k=top_k)


def test_lexical_cli_runs_with_torch_and_transformers_imports_forbidden():
    code = """import builtins, json, sys, tempfile
from pathlib import Path
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers'}:
        raise AssertionError('Unexpected model dependency: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from eval.baselines import run_baselines
from eval.baselines.scorers import FakeScorer
run_baselines.create_scorer = lambda *args: FakeScorer(lambda premise, claim: {'support': 0.8})
with tempfile.TemporaryDirectory() as directory:
    output = Path(directory) / 'result.json'
    assert run_baselines.main(['--model-type', 'minicheck', '--model-path', directory,
        '--dataset', 'eval/datasets/probe_v1.jsonl', '--kb', 'knowledge/base',
        '--retrieval', 'lexical', '--top-k', '2', '--output', str(output)]) == 0
    result = json.loads(output.read_text())
    assert result['meta']['retrieval'] == 'lexical' and len(result['rows']) == 36
    assert all(len(row['retrieved']) <= 2 for row in result['rows'])
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

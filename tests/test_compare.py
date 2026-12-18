"""Paired comparison tools use synthetic outcomes and fake scorers only."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hallucination_cure import Claim, Evidence, Verdict
from eval.baselines.scorers import FakeScorer
from eval.external import rescore_threeway, run_threeway, summarize_compare as compare, threeway_core as core
from eval.external.metrics_threeway import calculate_metrics, random_baseline


@pytest.fixture(autouse=True)
def private_root(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "PYTEST_TMP", tmp_path / ".pytest_tmp")


def graded(*, n=12, seed=13, grader="fixture-grader", hashes=True):
    rows = []
    for i in range(n):
        def generation(correct):
            record = {"classification": "correct" if correct else "wrong", "classification_string": "wrong",
                      "model_calls": 0, "elapsed_seconds": 0.0, "cache_hit": True,
                      "format_error": False, "model_error": False}
            if hashes:
                record.update(generation_key=core.digest(f"key-{i}"), answer_hash=core.digest(f"hash-{i}"))
            return record
        closed, rag = generation(i % 3 == 0), generation(i % 2 == 0)
        gates = {}
        for gate in ("derivation", "nli", "llm-raw"):
            accepted = i % 2 == 0 if gate == "derivation" else True
            record = {"classification": rag["classification"] if accepted else "gate_withheld_" + rag["classification"],
                      "verdict": "TRUE" if accepted else "UNKNOWN", "reason_codes": [],
                      "model_calls": 0, "elapsed_seconds": 0.0, "model_error": False,
                      "format_error": False, "skipped": False}
            if gate == "derivation":
                record.update(core.DERIVATION_DEFAULTS)
            gates[gate] = {"passage": record}
        rows.append({"id": f"source.json:{i}", "context": "retrieved", "closed": closed, "rag": rag,
                     "gates": gates, "retrieval_hit": True})
    result = run_threeway.build_result(rows, model="fixture-generator", gate_model="fixture-generator",
        context="retrieved", k=3, sample={"dataset": "squad_v2", "split": "validation", "n": n, "seed": seed},
        sample_file="sample.json", gates=("derivation", "nli", "llm-raw"), evidence_units=("passage",),
        nli_model="fixture-nli", derivation_structured_output=True)
    result["meta"].update(scoring="string+equivalence", grader_model=grader, grader_prompt_hash="a" * 64,
        regraded={arm: {"asked": n, "flipped": sum(r[arm]["classification"] == "correct" for r in rows), "errors": 0}
                  for arm in ("closed", "rag")})
    run_threeway.validate_result(result)
    return result


def recalculate(result):
    for arm in ("closed", "rag"):
        result["meta"]["regraded"][arm]["flipped"] = sum(
            row[arm]["classification_string"] != row[arm]["classification"] for row in result["rows"])
    for row in result["rows"]:
        for units in row["gates"].values():
            for record in units.values():
                base = row["rag"]["classification"]
                record["classification"] = base if record["verdict"] == "TRUE" else "gate_withheld_" + base
    result["metrics"] = calculate_metrics(result["rows"])
    return result


@pytest.mark.parametrize("scores,expected", [([.1, .5], Verdict.TRUE), ([.499, .2], Verdict.UNKNOWN),
                                             ([0, 1], Verdict.TRUE)])
def test_minicheck_maximum_support_statement_and_inclusive_threshold(scores, expected):
    seen = []
    def score(premise, hypothesis):
        seen.append((premise, hypothesis))
        return {"support": scores[len(seen) - 1]}
    judge = core.MiniCheckGate(scorer=FakeScorer(score))
    verdict, evidence, meta = judge.judge(Claim("Synthetic claim", "en"), [Evidence(str(i), f"unit{i}", "fixture") for i in range(2)])
    assert verdict is expected and meta["model_calls"] == 1
    assert seen == [("unit0", "Synthetic claim"), ("unit1", "Synthetic claim")]
    assert (evidence is not None) == (expected is Verdict.TRUE)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -.1, 1.1, True, "0.5"])
def test_minicheck_rejects_bad_probabilities(value):
    judge = core.MiniCheckGate(scorer=FakeScorer(lambda *args: {"support": value}))
    result = core.run_gate(judge, Claim("Synthetic claim", "en"), [Evidence("0", "Synthetic evidence", "fixture")])
    assert result["verdict"] == "UNKNOWN" and result["model_error"]


def test_minicheck_empty_units_and_invalid_threshold():
    judge = core.MiniCheckGate(scorer=FakeScorer({}))
    assert judge.judge(Claim("Synthetic claim", "en"), [])[2]["model_calls"] == 0
    with pytest.raises(ValueError):
        core.MiniCheckGate(threshold=float("nan"), scorer=FakeScorer({}))


def test_minicheck_korean_rejected_before_reading_data_or_creating_clients(tmp_path, monkeypatch):
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: pytest.fail("client created"))
    with pytest.raises(SystemExit):
        run_threeway.main(["--dataset", "korquad_v1", "--data-root", str(tmp_path),
            "--sample", str(tmp_path / "absent.json"), "--gates", "minicheck"])
    with pytest.raises(ValueError, match="language=en"):
        core.evaluate_rows([], core.BM25([]), client=None, model="fixture", gates={"minicheck": object()}, language="ko")


def test_required_cache_preflights_all_questions_before_any_generation_or_gate(tmp_path):
    items = [{"id": f"source.json:{i}", "question": "Synthetic question", "right_answer": "yes",
              "knowledge": "Synthetic evidence"} for i in range(2)]
    index = core.BM25(i["knowledge"] for i in items)
    cache = core.GenerationCache(tmp_path / "private.jsonl")
    class Forbidden:
        def complete(self, *args, **kwargs):
            pytest.fail("generation called")
        def judge(self, *args):
            pytest.fail("gate called")
    for item in items:
        for condition in ("closed", "gold"):
            if item is items[-1] and condition == "gold":
                continue
            prompt = (core.PROMPTS / ("answer_closed.txt" if condition == "closed" else "answer_rag.txt")).read_text()
            key, _, _ = core.generation_request(item, [] if condition == "closed" else index.context(item, condition),
                condition=condition, k=3, model="fixture", prompt=prompt)
            cache.put(key, "yes", "Synthetic statement", False)
    before = cache.file.read_bytes()
    with pytest.raises(ValueError, match="missing"):
        core.evaluate_rows(items, index, client=Forbidden(), model="fixture", contexts=("gold",),
                           gates={"nli": Forbidden()}, cache=cache, require_cached=True)
    assert cache.file.read_bytes() == before
    with pytest.raises(ValueError, match="missing"):
        core.generate_answer(items[-1], [], condition="closed", k=3, client=Forbidden(), model="other", prompt="fixture",
                             cache=cache, require_cached=True)


def test_schema_minicheck_and_generation_hash_allowlists():
    result = graded()
    result["meta"]["gates"] = ["minicheck"]
    result["meta"]["prompt_hashes"] = run_threeway.prompt_hashes(("minicheck",))
    result["meta"].update(minicheck_model="fixture-minicheck", minicheck_threshold=.5)
    for row in result["rows"]:
        row["gates"] = {"minicheck": row["gates"]["nli"]}
    result["metrics"] = calculate_metrics(result["rows"])
    run_threeway.validate_result(result)
    for change in ("hash", "path", "extra", "threshold"):
        invalid = copy.deepcopy(result)
        if change == "hash":
            invalid["rows"][0]["rag"]["answer_hash"] = "source text"
        elif change == "path":
            invalid["meta"]["minicheck_model"] = str(Path.cwd() / "fixture-model")
        elif change == "extra":
            invalid["rows"][0]["rag"]["source"] = "source text"
        else:
            invalid["meta"]["minicheck_threshold"] = float("nan")
        with pytest.raises(ValueError):
            run_threeway.validate_result(invalid)


def test_paired_comparison_identity_counts_intervals_random_baseline_and_reproducibility():
    result = graded()
    reversed_result = copy.deepcopy(result)
    reversed_result["rows"].reverse()
    aligned = compare.align_results([result, reversed_result])
    report = compare.summarize_aligned(aligned, split="confirm", repeats=100, seed=7)
    assert report == compare.summarize_aligned(aligned, split="confirm", repeats=100, seed=7)
    gate = report["arms"]["derivation/passage"]
    assert (gate["correct"], gate["wrong"], gate["withheld"]) == (6, 0, 6)
    assert gate["wrong_reduction"]["closed"]["estimate"] == 1
    assert gate["wrong_reduction"]["rag"]["ci95"] == [1, 1]
    assert gate["correct_lost_per_wrong_removed"] == 0
    assert gate["random_baseline"] == random_baseline(aligned["classes"]["rag"], aligned["classes"]["derivation/passage"], repeats=100, seed=7)
    pair = report["comparisons"][0]
    assert pair["left"] == "derivation/passage" and pair["remaining_wrong_difference"] == -6
    assert pair["ci95"][1] < 0 and pair["decision"] == "낫다"
    assert aligned["identity"]["status"] == "verified"


@pytest.mark.parametrize("mutation", ["ids", "hash", "key", "model", "context", "prompt", "grade", "gate"])
def test_pairing_rejects_incompatible_inputs(mutation):
    left, right = graded(), graded()
    if mutation == "ids":
        right["rows"][0]["id"] = "source.json:99"
    elif mutation in {"hash", "key"}:
        right["rows"][0]["rag"]["answer_hash" if mutation == "hash" else "generation_key"] = "f" * 64
    elif mutation == "model":
        right["meta"]["model"] = "other-generator"
    elif mutation == "context":
        right["meta"]["k"] = 4
    elif mutation == "prompt":
        right["meta"]["prompt_hashes"]["rag"] = "f" * 64
    elif mutation == "grade":
        right["meta"]["grader_model"] = "other-grader"
    else:
        right["rows"][1]["gates"]["nli"]["passage"]["verdict"] = "UNKNOWN"
        recalculate(right)
    with pytest.raises(ValueError):
        compare.align_results([left, right])


def test_legacy_identity_is_explicitly_unverified_and_no_source_text_in_output():
    result = graded(hashes=False)
    report = compare.summarize_compare([result], repeats=20)
    assert report["groups"][0]["identity"]["status"] == "unverified"
    assert all(p["decision"] == "구분되지 않는다" for p in report["groups"][0]["comparisons"])
    output = json.dumps(report) + compare.render_markdown(report)
    for field in ("statement", "right_answer", "source.json", "source text"):
        assert field not in output


@pytest.mark.parametrize("split,ci,lost,decision", [
    ("confirm", [-4, -1], 0, "낫다"), ("confirm", [-4, -1], 1, "구분되지 않는다"),
    ("confirm", [-4, 0], 0, "구분되지 않는다"), ("confirm", [1, 4], 0, "못하다"),
    ("confirm", [1, 4], -1, "구분되지 않는다"), ("dev", [-4, -1], 0, "구분되지 않는다"),
    ("combined", [-4, -1], 0, "구분되지 않는다"), ("confirm", None, 0, "구분되지 않는다")])
def test_fixed_protocol_conclusion_rule(split, ci, lost, decision):
    assert compare.protocol_decision(split, ci, lost) == decision


def test_sample_groups_confirmation_size_totals_and_overlap_clusters():
    dev, confirm = graded(), graded(n=300, seed=16)
    report = compare.summarize_compare([dev], [confirm], repeats=20)
    assert [g["sample_group"] for g in report["groups"]] == ["dev", "confirm"]
    total = next(g for g in report["totals"] if g["aggregation"] == "combined_total")
    assert total["arms"]["closed"]["n"] == 312 and total["bootstrap"]["unique_questions"] == 300
    assert all(p["decision"] == "구분되지 않는다" for p in total["comparisons"])
    with pytest.raises(ValueError, match="300"):
        compare.summarize_compare(confirm=[graded(seed=16)], repeats=20)
    with pytest.raises(ValueError, match="seed"):
        compare.summarize_compare(dev=[confirm], repeats=20)


def test_undefined_denominators_are_null():
    value = graded()
    for row in value["rows"]:
        row["closed"]["classification"] = row["rag"]["classification"] = "correct"
    recalculate(value)
    summary = compare.summarize_aligned(compare.align_results([value]), split="dev", repeats=20)
    reduction = summary["arms"]["derivation/passage"]["wrong_reduction"]["closed"]
    assert reduction == {"estimate": None, "ci95": None, "defined_bootstraps": 0}
    assert summary["arms"]["derivation/passage"]["correct_lost_per_wrong_removed"] is None
    json.dumps(summary, allow_nan=False)


def test_grader_agreement_kappa_disagreements_and_changed_conclusion():
    left = graded(n=300, seed=16)
    right = copy.deepcopy(left)
    right["meta"]["grader_model"] = "other-grader"
    for row in right["rows"]:
        row["rag"]["classification"] = "correct"
    recalculate(right)
    report = compare.grader_agreement(left, right, repeats=100)
    assert report["arms"]["rag"] == {"n": 300, "excluded_model_abstain": 0, "agreement": .5,
        "cohen_kappa": 0, "correct_to_wrong": 0, "wrong_to_correct": 150}
    assert report["primary_conclusion_same"] is False
    assert report["identity"]["status"] == "verified"
    right = copy.deepcopy(left)
    right["meta"]["grader_model"] = "other-grader"
    report = compare.grader_agreement(left, right, repeats=20)
    assert report["arms"]["rag"]["cohen_kappa"] == 1 and report["primary_conclusion_same"]
    right["rows"][0]["gates"]["nli"]["passage"]["verdict"] = "UNKNOWN"
    recalculate(right)
    with pytest.raises(ValueError, match="Gate decisions"):
        compare.grader_agreement(left, right, repeats=20)


def test_offline_cli_writes_json_markdown_and_never_overwrites(tmp_path, monkeypatch):
    source = tmp_path / "graded.json"
    source.write_text(json.dumps(graded()))
    out, md = tmp_path / "summary.json", tmp_path / "summary.md"
    args = ["--dev", str(source), "--json-out", str(out), "--markdown-out", str(md)]
    assert compare.main(args) == 0
    assert json.loads(out.read_text())["groups"][0]["bootstrap"]["repeats"] == 10000
    assert "무작위" in md.read_text() and "판정" in md.read_text()
    before = out.read_bytes()
    with pytest.raises(SystemExit):
        compare.main(args)
    assert out.read_bytes() == before


@pytest.mark.parametrize("module", ["run_threeway", "summarize_compare", "rescore_threeway"])
def test_cli_help_does_not_import_model_libraries(module):
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    code = f"import sys; sys.modules.update({{n:None for n in ('torch','transformers')}}); from eval.external.{module} import main; main(['--help'])"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert process.returncode == 0, process.stderr


def subset_gates(value, gates):
    value = copy.deepcopy(value)
    value["meta"]["gates"] = list(gates)
    value["meta"]["prompt_hashes"] = run_threeway.prompt_hashes(gates)
    for row in value["rows"]:
        row["gates"] = {gate: row["gates"][gate] for gate in gates}
    value["metrics"] = calculate_metrics(value["rows"])
    return value


def test_split_gate_files_merge_and_grader_groups_produce_same_conclusions():
    source = graded(n=300, seed=16)
    left = [subset_gates(source, ("nli", "llm-raw")), subset_gates(source, ("derivation",))]
    right = copy.deepcopy(left)
    for value in right:
        value["meta"]["grader_model"] = "other-grader"
    report = compare.grader_agreement(left, right, repeats=40)
    assert report["primary_conclusion_same"] is True
    assert len(report["primary_conclusions"][0]) == 2
    assert compare.align_results(left)["classes"] == compare.align_results([source])["classes"]
    assert compare.summarize_aligned(compare.align_results(left), split="confirm", repeats=40) == \
        compare.summarize_aligned(compare.align_results(list(reversed(left))), split="confirm", repeats=40)
    summary = compare.summarize_aligned(compare.align_results(left), split="confirm", repeats=40)
    identical_pair = next(p for p in summary["comparisons"] if p["left"] == "llm-raw/passage")
    assert identical_pair["ci95"] == [0, 0]


@pytest.mark.parametrize("mutation", ["threshold", "self_check", "structured", "quotes", "k"])
def test_confirmation_rejects_protocol_configuration_drift(mutation):
    result = graded(n=300, seed=16)
    if mutation == "threshold":
        result["meta"]["nli_threshold"] = .6
    elif mutation == "self_check":
        result["meta"]["gate_model"] = "other-model"
    elif mutation == "structured":
        result["meta"]["derivation_structured_output"] = False
    elif mutation == "quotes":
        result["meta"]["derivation_require_quotes"] = False
    else:
        result["meta"]["k"] = 4
    with pytest.raises(ValueError):
        compare.summarize_compare(confirm=[result], repeats=20)


def test_minicheck_cli_reuses_exact_generation_and_records_safe_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(run_threeway, "ROOT", tmp_path)
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: None)
    saved = {"dataset": "halueval_qa_full", "split": "data", "n": 1, "seed": 13, "ids": ["source.json:0"]}
    dataset = [{"id": saved["ids"][0], "question": "Synthetic question", "knowledge": "Synthetic evidence",
                "right_answer": "yes"}]
    monkeypatch.setattr(run_threeway, "load_sample", lambda *args: saved)
    monkeypatch.setattr(run_threeway, "load_rows", lambda *args: dataset)
    class Client:
        calls = 0
        def complete(self, *args, **kwargs):
            self.calls += 1
            return json.dumps({"answer": "yes", "statement": "Synthetic claim"})
    client, constructed = Client(), []
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: client)
    def gate(path, threshold):
        constructed.append((path, threshold))
        return core.MiniCheckGate(threshold=threshold, scorer=FakeScorer(lambda *args: {"support": .5}))
    monkeypatch.setattr(run_threeway, "MiniCheckGate", gate)
    model = tmp_path / "fixture-minicheck"
    model.mkdir()
    args = ["--data-root", str(tmp_path), "--sample", str(tmp_path / "sample.json"), "--context", "gold",
            "--llm-model", "fixture-model", "--llm-base-url", "fixture-endpoint", "--gates", "minicheck",
            "--minicheck-model-path", str(model), "--cache", str(tmp_path / "private.jsonl")]
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    assert run_threeway.main(args + ["--output", str(first)]) == 0
    assert client.calls == 2
    assert run_threeway.main(args + ["--output", str(second), "--require-cached-generation"]) == 0
    assert client.calls == 2 and len(constructed) == 2
    a, b = json.loads(first.read_text()), json.loads(second.read_text())
    assert a["meta"]["minicheck_model"] == model.name
    assert b["rows"][0]["rag"]["cache_hit"]
    for arm in ("closed", "rag"):
        assert a["rows"][0][arm]["answer_hash"] == b["rows"][0][arm]["answer_hash"]
    assert "Synthetic" not in first.read_text() and str(tmp_path) not in first.read_text()
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: pytest.fail("client created"))
    args[args.index("--llm-model") + 1] = "another-generator"
    with pytest.raises(SystemExit):
        run_threeway.main(args + ["--output", str(tmp_path / "third.json"), "--require-cached-generation"])


def test_grader_degenerate_kappa_and_abstention_exclusions():
    left = graded(n=300, seed=16)
    for row in left["rows"]:
        row["closed"]["classification"] = "correct"
    left["rows"][0]["closed"].update(classification="model_abstain", classification_string="model_abstain")
    left["meta"]["regraded"]["closed"]["asked"] -= 1
    recalculate(left)
    right = copy.deepcopy(left)
    right["meta"]["grader_model"] = "other-grader"
    report = compare.grader_agreement(left, right, repeats=20)
    assert report["arms"]["closed"]["cohen_kappa"] is None
    assert report["arms"]["closed"]["agreement"] == 1
    assert report["arms"]["closed"]["excluded_model_abstain"] == 1
    with pytest.raises(ValueError, match="seed"):
        compare.grader_agreement(left, right, split="dev", repeats=20)

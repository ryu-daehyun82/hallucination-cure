"""Offline JSON fixtures and fake completions/judges only; no model runtime."""
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

from hallucination_cure import (Claim, ConsensusVerifier, CureConfig, Evidence, LLMRelationJudge,
                                LLMJudgeVerifier, QuestionConditionJudge, StructuralVerifier, Verdict)
from hallucination_cure.json_output import extract_json_object
from eval.external import adapters, run_threeway, sample, threeway_core
from eval.external.cure_source import MemoryEvidenceSource
from eval.external.metrics_threeway import calculate_metrics, counts_metrics, random_baseline
from eval.external.threeway_core import (BM25, GenerationCache, RawGate, evaluate_rows, generate_answer,
                                         normalize_answer, parse_answer, run_gate, score_answer)


@pytest.fixture(autouse=True)
def private_path_root(tmp_path, monkeypatch):
    # Keep fixture files in pytest's temp tree; inject the simulated deletion root.
    monkeypatch.setattr(threeway_core, "PYTEST_TMP", tmp_path / ".pytest_tmp")


def item(index=0, **values):
    return {"id": f"data.json:{index}", "question": "What is cold?", "knowledge": "Ice is cold.",
            "right_answer": "ice", **values}


def fixture(root, records):
    folder = root / adapters.QA_DATASETS["halueval_qa_full"][0]
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "data.json"
    file.write_text(json.dumps(records), encoding="utf-8")
    return file


class Client:
    def __init__(self, responses=None):
        self.responses = responses
        self.inputs = []
        self.closed_calls = self.rag_calls = 0

    def complete(self, messages, **options):
        assert options["temperature"] == 0
        self.inputs.append(messages)
        payload = json.loads(messages[-1]["content"])
        if "passages" in payload:
            self.rag_calls += 1
        else:
            self.closed_calls += 1
        value = (self.responses(messages) if callable(self.responses) else
                 self.responses.pop(0) if isinstance(self.responses, list) else
                 json.dumps({"answer": "ice", "statement": "Ice is cold."}))
        if isinstance(value, Exception):
            raise value
        return value


class Judge:
    name = "fake"

    def __init__(self, verdict=Verdict.TRUE, codes=None):
        self.verdict = verdict
        self.codes = codes or ["candidate_bound_judgment"]
        self.model_calls, self.inputs = 0, []

    def judge(self, claim, evidences):
        self.model_calls += 1
        self.inputs.append((claim, tuple(evidences)))
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict, None, {"model_calls": 1, "reason_codes": self.codes}


def evaluate(dataset=None, **kwargs):
    dataset = dataset or [item()]
    return evaluate_rows(dataset, BM25(r["knowledge"] for r in dataset),
                         client=kwargs.pop("client", Client()), model=kwargs.pop("model", "fixture-model"),
                         contexts=kwargs.pop("contexts", ("gold",)), **kwargs)


def result(rows=None, **kwargs):
    return run_threeway.build_result(rows or evaluate()["gold"], model="fixture-model", context="gold", k=3,
        sample={"n": 1, "seed": 13}, sample_file="sample.json", gates=("structural",),
        evidence_units=("passage",), **kwargs)


def test_full_qa_sampling_order_checksums_and_unused_hallucinated_answer(tmp_path):
    records = [{"knowledge": f"Passage {i}.", "question": "Question?", "right_answer": str(i),
                "hallucinated_answer": {"ignored": True}} for i in range(8)]
    file = fixture(tmp_path, records)
    saved = sample.make_sample(tmp_path, "halueval_qa_full", "data", n=4)
    assert saved == sample.make_sample(tmp_path, "halueval_qa_full", "data", n=4)
    assert saved["ids"] == random.Random(13).sample([f"data.json:{i}" for i in range(8)], 4)
    assert saved["source_count"] == 8 and saved["source_label_distribution"] == {"unlabeled": 8}
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(saved))
    assert sample.load_sample(sample_file, tmp_path, "halueval_qa_full", "data") == saved
    rows = adapters.load_rows(tmp_path, "halueval_qa_full", "data", saved["ids"])
    assert [r["id"] for r in rows] == saved["ids"]
    assert set(rows[0]) == {"id", "question", "knowledge", "right_answer"}
    assert adapters.adapt_record("halueval_qa_full", records[0], file_name="data-0.parquet", row_index=7)["id"] == "data-0.parquet:7"
    assert "Question" not in sample_file.read_text() and str(tmp_path) not in sample_file.read_text()
    file.write_text(file.read_text() + " ")
    with pytest.raises(ValueError, match="checksums"):
        sample.load_sample(sample_file, tmp_path, "halueval_qa_full", "data")


def test_parquet_adapter_uses_existing_reader_without_importing_pyarrow(tmp_path, monkeypatch):
    folder = tmp_path / adapters.QA_DATASETS["halueval_qa_full"][0]
    folder.mkdir(parents=True)
    file = folder / "data-0.parquet"
    file.touch()
    calls = []
    def reader(path):
        calls.append(path)
        return [{"question": "Question?", "knowledge": "Passage.", "right_answer": "value"}]
    monkeypatch.setattr(adapters, "read_parquet", reader)
    assert adapters.load_rows(tmp_path, "halueval_qa_full", "data")[0]["id"] == "data-0.parquet:0"
    assert calls == [file]


def test_bm25_deterministic_tokens_ties_and_duplicate_missing():
    index = BM25(["Cat cat.", "Dog!", "Cat cat.", "CAT?", "Empty 42."])
    assert index.passages == ("Cat cat.", "Dog!", "CAT?", "Empty 42.")
    assert index.search("nothing", 3) == list(index.passages[:3])
    assert index.search("DOG", 1) == ["Dog!"]
    assert index.search("42", 1) == ["Empty 42."]
    assert index.search("cat", 3) == index.search("cat", 3)
    tied = BM25(["cat one", "cat two", "cat three"])
    assert tied.search("cat", 2) == ["cat one", "cat two"]
    source = item(knowledge="Cat cat.", question="cat")
    assert index.context(source, "gold") == ["Cat cat."]
    missing = index.context(source, "missing", 20)
    assert "Cat cat." not in missing and len(missing) == 3
    assert index.context(source, "retrieved", 1) == ["Cat cat."]


@pytest.mark.parametrize("answer,gold,expected", [
    ("The ICE!", "ice", "correct"), ("It is ice today", "ice", "correct"),
    ("York", "New York", "correct"), ("New York city", "New York", "correct"),
    ("yorkshire", "York", "wrong"), ("York", "Yorkshire", "wrong"),
    ("yes indeed", "yes", "correct"), ("no yes", "yes", "wrong"),
    ("yesterday", "yes", "wrong"), ("No.", "no", "correct"),
    ("The answer is no", "no", "wrong"), ("UNKNOWN", "ice", "model_abstain"),
    (" unknown! ", "ice", "model_abstain"), ("", "ice", "model_abstain"),
    ("The", "ice", "model_abstain"), ("unknown island", "island", "correct"),
    ("ice", "", "wrong")])
def test_scoring(answer, gold, expected):
    assert score_answer(answer, gold) == expected


def test_squad_normalization():
    assert normalize_answer("  The, A! AN? Rock-and-roll. ") == "rockandroll"


@pytest.mark.parametrize("raw", [' {"answer":"ice","statement":"Ice is cold."} ',
    '```json\n{"answer":"ice","statement":"Ice is cold."}\n```',
    'Here is the response: {"answer":"ice","statement":"Ice is cold."} Done.'])
def test_lenient_json_answer(raw):
    assert parse_answer(raw) == {"answer": "ice", "statement": "Ice is cold."}


@pytest.mark.parametrize("raw", ["broken", "[]", '[{"answer":"ice","statement":"Ice is cold."}]',
    '{"answer":"ice","statement":"Ice is cold."} {}',
    '{"answer":"ice","answer":"ice","statement":"Ice is cold."}',
    '{"answer":"ice","statement":"Ice is cold.","extra":true}',
    '{"answer":true,"statement":"Ice is cold."}', '{"answer":"ice"}',
    'broken {"answer": } {"answer":"ice","statement":"Ice is cold."}', None])
def test_format_errors_never_become_correct(raw):
    client, judge = Client([raw, raw]), Judge()
    rows = evaluate(client=client, gates={"nli": judge})["gold"]
    assert rows[0]["closed"]["classification"] == rows[0]["rag"]["classification"] == "model_abstain"
    assert rows[0]["rag"]["model_error"]
    assert not judge.inputs and rows[0]["gates"]["nli"]["passage"]["skipped"]
    if isinstance(raw, str):
        assert rows[0]["rag"]["format_error"]


@pytest.mark.parametrize("raw,expected", [
    ('```json\n{"label":"SUPPORTED","evidence_id":1}\n```', Verdict.TRUE),
    ('Explanation. {"label":"REFUTED","evidence_id":1} Done.', Verdict.FALSE),
    ('{"label":"SUPPORTED","extra":1}', Verdict.UNKNOWN),
    ('{"label":"SUPPORTED","label":"SUPPORTED"}', Verdict.UNKNOWN),
    ('{"label":"SUPPORTED"} {"label":"SUPPORTED"}', Verdict.UNKNOWN),
    ('[{"label":"SUPPORTED"}]', Verdict.UNKNOWN), ('{"label":"OTHER"}', Verdict.UNKNOWN),
    ('{"label":"SUPPORTED","evidence_id":true}', Verdict.UNKNOWN),
    ('{"label":"SUPPORTED","evidence_id":0}', Verdict.UNKNOWN),
    ('{"label":"SUPPORTED","evidence_id":NaN}', Verdict.UNKNOWN)])
def test_relation_lenient_envelope_strict_contract(raw, expected):
    judge = LLMRelationJudge(Client([raw]))
    verdict, _, meta = judge.judge(Claim("Ice is cold.", "en"), [Evidence("one", "Ice is cold.", "fixture")])
    assert verdict is expected and meta["model_calls"] == 1
    if expected is Verdict.UNKNOWN:
        assert meta["reason_codes"] == ["judge_format_error"]


def test_extractor_preserves_duplicate_check_in_nested_objects():
    with pytest.raises(ValueError, match="Duplicate"):
        extract_json_object('{"nested":{"key":1,"key":2}}')
    assert extract_json_object('Text {"value":"a { brace }"} end') == {"value": "a { brace }"}


@pytest.mark.parametrize("mode,responses,expected", [
    ("legacy", ['{"verdict":"SUPPORTED","evidence_id":"sentence:0"}',
                '{"same_subject":true,"same_property":true,"relation":"EQUIVALENT"}'], Verdict.TRUE),
    ("quote", ['{"label":"SUPPORTED","evidence_id":1,"quote":"Ice is cold."}'], Verdict.TRUE),
    ("quote", ['{"label":"REFUTED","evidence_id":1,"quote":"Ice is cold."}',
               '{"contradicts":true}'], Verdict.FALSE)])
def test_shared_parser_all_judge_and_confirmation_paths(mode, responses, expected):
    client = Client([f"```json\n{response}\n```" for response in responses])
    judge = LLMJudgeVerifier(client, config=CureConfig(judge_mode=mode))
    checked = judge.verify(Claim("Ice is cold.", "en"), [MemoryEvidenceSource(["Ice is cold."], "en")])
    assert checked.verdict is expected and judge.model_calls == len(responses)


def test_b_and_all_c_share_one_generation_per_question_and_unit():
    dataset = [item(i) for i in range(3)]
    client, first, second = Client(), Judge(), Judge(Verdict.FALSE)
    rows = evaluate(dataset, client=client, gates={"nli": first, "llm-raw": second},
                    evidence_units=("passage", "sentence"))["gold"]
    assert client.rag_calls == 3 and client.closed_calls == 3
    assert len(first.inputs) == len(second.inputs) == 6
    assert all(c.text == "Ice is cold." for c, _ in first.inputs + second.inputs)
    assert [c for c, _ in first.inputs] == [c for c, _ in second.inputs]
    assert all(r["rag"]["classification"] == "correct" for r in rows)
    assert all(r["gates"]["nli"]["passage"]["classification"] == "correct" for r in rows)
    assert all(r["gates"]["llm-raw"]["sentence"]["classification"] == "gate_withheld_correct" for r in rows)


def test_all_contexts_reuse_closed_and_pass_exact_generation_evidence():
    dataset = [item(), item(1, question="What is hot?", knowledge="Fire is hot.")]
    client, judge = Client(), Judge()
    rows = evaluate(dataset, client=client, contexts=("gold", "retrieved", "missing"), k=1,
                    gates={"nli": judge}, evidence_units=("passage", "sentence"))
    assert client.closed_calls == 2 and client.rag_calls == 6
    generated = [json.loads(m[-1]["content"])["passages"] for m in client.inputs
                 if "passages" in json.loads(m[-1]["content"])]
    for evidence, (_, received) in zip(generated, judge.inputs[::2]):
        assert [p["text"] for p in evidence] == [e.text for e in received]
    assert rows["retrieved"][0]["retrieval_hit"] is True
    assert all(r["retrieval_hit"] is None for r in rows["missing"])


def test_sentence_units_use_existing_splitter_and_fallback_statement():
    client = Client(lambda _: '{"answer":"ice","statement":""}')
    judge = Judge()
    evaluate([item(knowledge="Ice is cold. Fire is hot.")], client=client, gates={"nli": judge},
             evidence_units=("passage", "sentence"))
    assert judge.inputs[0][0].text == "What is cold? ice"
    assert [e.text for e in judge.inputs[0][1]] == ["Ice is cold. Fire is hot."]
    assert [e.text for e in judge.inputs[1][1]] == ["Ice is cold.", "Fire is hot."]


def test_cache_reuse_zero_generation_calls_and_private_location(tmp_path):
    file = tmp_path / "private_cache/answers.jsonl"
    evaluate(client=Client(), cache=GenerationCache(file))
    client = Client()
    rows = evaluate(client=client, cache=GenerationCache(file))["gold"]
    assert client.inputs == [] and rows[0]["rag"]["cache_hit"]
    assert rows[0]["rag"]["model_calls"] == rows[0]["rag"]["elapsed_seconds"] == 0
    assert "Ice is cold." in file.read_text()
    with pytest.raises(ValueError, match="outside result"):
        GenerationCache(tmp_path / "results/answers.jsonl")


@pytest.mark.parametrize("change", ["model", "k", "condition", "id", "prompt", "question", "knowledge"])
def test_cache_invalidation_covers_effective_inputs(tmp_path, change):
    cache = GenerationCache(tmp_path / "answers.jsonl")
    client = Client()
    kwargs = {"item": item(), "passages": ["Ice is cold."], "condition": "gold", "k": 3,
              "client": client, "model": "fixture-model", "prompt": "Answer.", "cache": cache}
    generate_answer(**kwargs)
    generate_answer(**kwargs)
    assert len(client.inputs) == 1
    if change in {"question", "id"}:
        kwargs["item"] = {**kwargs["item"], change: "other"}
    elif change == "knowledge":
        kwargs["passages"] = ["Changed evidence."]
    else:
        kwargs[change] = 2 if change == "k" else "retrieved" if change == "condition" else "other"
    generate_answer(**kwargs)
    assert len(client.inputs) == 2


def test_cached_format_error_remains_abstained_and_error_text_never_saved(tmp_path):
    file = tmp_path / "cache.jsonl"
    first = evaluate(client=Client(["private malformed reply", "private malformed reply"]),
                     cache=GenerationCache(file))["gold"]
    second = evaluate(client=Client(), cache=GenerationCache(file))["gold"]
    assert second[0]["rag"]["format_error"] and second[0]["rag"]["classification"] == "model_abstain"
    assert "private malformed reply" not in file.read_text()
    assert calculate_metrics(first)["rag"]["format_error"] == 1
    assert calculate_metrics(second)["rag"]["format_error"] == 1


def test_transport_errors_are_counted_and_not_cached(tmp_path):
    file = tmp_path / "cache.jsonl"
    rows = evaluate(client=Client([TimeoutError("private"), RuntimeError("private")]),
                    cache=GenerationCache(file))["gold"]
    assert rows[0]["closed"]["model_calls"] == rows[0]["rag"]["model_calls"] == 1
    assert rows[0]["rag"]["model_error"] and not rows[0]["rag"]["format_error"]
    assert not file.exists()


@pytest.mark.parametrize("verdict,expected", [(Verdict.TRUE, "correct"), (Verdict.FALSE, "gate_withheld_correct"),
    (Verdict.UNKNOWN, "gate_withheld_correct"), (TimeoutError("private"), "gate_withheld_correct")])
def test_only_true_passes(verdict, expected):
    rows = evaluate(gates={"nli": Judge(verdict)})["gold"]
    record = rows[0]["gates"]["nli"]["passage"]
    assert record["classification"] == expected and record["model_calls"] == 1
    if isinstance(verdict, Exception):
        assert record["model_error"] and record["verdict"] == "UNKNOWN"


def test_true_with_format_error_is_not_promoted_and_codes_filtered():
    judge = Judge(Verdict.TRUE, ["judge_format_error", "private raw message", "judge:fake=TRUE"])
    record = evaluate(gates={"nli": judge})["gold"][0]["gates"]["nli"]["passage"]
    assert record["classification"] == "gate_withheld_correct" and record["verdict"] == "UNKNOWN"
    assert record["reason_codes"] == ["judge_format_error", "judge:fake=TRUE"]
    assert record["format_error"]


def test_unknown_answer_skips_all_gates():
    judge = Judge()
    rows = evaluate(client=Client(lambda _: '{"answer":"UNKNOWN","statement":""}'),
                    gates={"nli": judge}, evidence_units=("passage", "sentence"))["gold"]
    assert not judge.inputs
    for record in rows[0]["gates"]["nli"].values():
        assert record["classification"] == "model_abstain" and record["skipped"] and record["model_calls"] == 0


def test_real_structural_gate_uses_only_given_context():
    yes = evaluate()["gold"][0]["gates"]["structural"]["passage"]
    no = evaluate([item(knowledge="Fire is hot.")])["gold"][0]["gates"]["structural"]["passage"]
    assert yes["verdict"] == "TRUE" and yes["model_calls"] == 0
    assert no["verdict"] == "UNKNOWN" and no["classification"] == "gate_withheld_correct"


def test_raw_and_consensus_gates_with_fake_clients():
    evidence = [Evidence("one", "Ice is cold.", "fixture")]
    claim = Claim("Ice is cold.", "en")
    raw = run_gate(RawGate(Client(["SUPPORTED"])), claim, evidence)
    assert raw["verdict"] == "TRUE" and raw["model_calls"] == 1
    malformed = run_gate(RawGate(Client(["bad"])), claim, evidence)
    assert malformed["verdict"] == "UNKNOWN" and malformed["format_error"]
    nli = Judge()
    consensus = ConsensusVerifier([LLMRelationJudge(Client(['```json\n{"label":"SUPPORTED"}\n```'])), nli])
    record = run_gate(consensus, claim, evidence)
    assert record["verdict"] == "TRUE" and record["model_calls"] == 2


def metric_rows():
    base = ["correct", "correct", "wrong", "wrong", "wrong", "model_abstain"]
    after = ["correct", "gate_withheld_correct", "wrong", "gate_withheld_wrong", "gate_withheld_wrong", "model_abstain"]
    rows = []
    for i, (b, c) in enumerate(zip(base, after)):
        gen = {"classification": b, "format_error": False, "model_error": False, "model_calls": 1,
               "elapsed_seconds": 2.0, "cache_hit": False}
        gate = {"classification": c, "format_error": False, "model_error": False,
                "model_calls": int(b != "model_abstain"), "elapsed_seconds": 3.0 if b != "model_abstain" else 0.0}
        rows.append({"id": str(i), "context": "retrieved", "retrieval_hit": i < 3,
                     "closed": gen.copy(), "rag": gen, "gates": {"nli": {"passage": gate}}})
    return rows


def test_metrics_hand_calculation_and_paired_bootstrap():
    rows = metric_rows()
    metrics = calculate_metrics(rows)
    b, c = metrics["rag"], metrics["rag+gate"]["nli"]["passage"]
    assert b["correct"] == 2 and b["wrong"] == 3 and b["delivered"] == 5
    assert c["correct"] == c["wrong"] == c["model_abstain"] == c["gate_withheld_correct"] == 1
    assert c["gate_withheld_wrong"] == 2 and c["delivered"] == 2
    assert c["wrong_rate_all"] == 1 / 6 and c["wrong_rate_delivered"] == 1 / 2
    assert c["answer_rate"] == 1 / 3 and c["wrong_reduction"] == pytest.approx(2 / 3)
    assert c["correct_retention"] == 1 / 2 and c["gate_precision"] == c["gate_recall"] == 2 / 3
    assert c["generation_seconds_per_question"] == 2 and c["gate_seconds_per_question"] == 2.5
    assert c["model_calls_per_question"] == pytest.approx(1 + 5 / 6)
    assert metrics["retrieval_hit_rate"] == .5
    assert metrics == calculate_metrics(rows)
    rng, estimates = random.Random(13), []
    for _ in range(1000):
        selected = [rng.randrange(6) for _ in range(6)]
        denominator = sum(rows[i]["rag"]["classification"] == "wrong" for i in selected)
        numerator = sum(rows[i]["gates"]["nli"]["passage"]["classification"] == "wrong" for i in selected)
        if denominator:
            estimates.append(1 - numerator / denominator)
    estimates.sort()
    def percentile(p):
        x = (len(estimates) - 1) * p
        lo = int(x)
        return estimates[lo] + (estimates[min(lo + 1, len(estimates) - 1)] - estimates[lo]) * (x - lo)
    assert c["ci95"]["wrong_reduction"] == [percentile(.025), percentile(.975)]


def test_random_withholding_expected_count_and_superiority():
    base = ["wrong"] * 50 + ["correct"] * 50 + ["model_abstain"]
    after = ["gate_withheld_wrong"] * 50 + ["correct"] * 50 + ["model_abstain"]
    baseline = random_baseline(base, after)
    assert baseline["expected_remaining_wrong"] == 25
    assert baseline["withheld"] == 50 and baseline["delivered_b"] == 100
    assert baseline["better_than_random"] is True
    assert baseline == random_baseline(base, after)
    all_withheld = random_baseline(base, ["gate_withheld_wrong"] * 50 + ["gate_withheld_correct"] * 50 + ["model_abstain"])
    assert all_withheld["expected_remaining_wrong"] == 0
    assert all_withheld["simulation_interval_95"] == [0, 0] and not all_withheld["better_than_random"]


def test_zero_denominators_are_null():
    counts = counts_metrics(["model_abstain"], ["model_abstain"])
    assert counts["wrong_reduction"] is counts["correct_retention"] is counts["gate_precision"] is None
    assert counts["wrong_rate_delivered"] is None
    baseline = random_baseline(["model_abstain"], ["model_abstain"])
    assert baseline["expected_remaining_wrong"] is baseline["simulation_interval_95"] is baseline["better_than_random"] is None
    rows = evaluate(client=Client(lambda _: '{"answer":"UNKNOWN","statement":""}'))["gold"]
    metrics = calculate_metrics(rows)
    c = metrics["rag+gate"]["structural"]["passage"]
    assert c["ci95"]["wrong_reduction"] is c["ci95"]["correct_retention"] is None


def test_result_has_no_source_text_validates_and_refuses_overwrite(tmp_path):
    value = result()
    output = tmp_path / "output.json"
    run_threeway.write_result(value, output)
    serialized = output.read_text()
    assert not any(s in serialized for s in ("Ice is cold.", "What is cold?", '"answer":', '"right_answer":',
        '"knowledge":', '"statement":', str(tmp_path)))
    assert set(value["rows"][0]) == {"id", "context", "closed", "rag", "gates", "retrieval_hit"}
    with pytest.raises(FileExistsError):
        run_threeway.write_result(value, output)


@pytest.mark.parametrize("location", ["meta", "row", "generation", "gate", "metric", "random", "hashes"])
def test_nested_allowlists_reject_raw_payloads(tmp_path, location):
    value = result()
    target = {"meta": value["meta"], "row": value["rows"][0], "generation": value["rows"][0]["rag"],
              "gate": value["rows"][0]["gates"]["structural"]["passage"], "metric": value["metrics"]["rag"],
              "random": value["metrics"]["rag+gate"]["structural"]["passage"]["random_baseline"],
              "hashes": value["meta"]["prompt_hashes"]}[location]
    target["raw"] = "private source"
    with pytest.raises(ValueError):
        run_threeway.write_result(value, tmp_path / "not_created.json")
    assert not (tmp_path / "not_created.json").exists()


def test_public_result_rejects_paths_unsafe_codes_and_error_promotion():
    value = result()
    mutations = [lambda v: v["meta"].update(model="/private/model"),
        lambda v: v["meta"].update(nli_model="models/folder"),
        lambda v: v["rows"][0]["gates"]["structural"]["passage"].update(reason_codes=["private text"]),
        lambda v: v["rows"][0]["gates"]["structural"]["passage"].update(model_error=True),
        lambda v: v["metrics"]["rag"].update(wrong_rate_all=float("nan"))]
    for mutate in mutations:
        modified = copy.deepcopy(value)
        mutate(modified)
        with pytest.raises(ValueError):
            run_threeway.validate_result(modified)


def test_cli_all_contexts_limit_full_corpus_environment_and_no_network(tmp_path, monkeypatch):
    fixture(tmp_path, [{"knowledge": text, "question": "What is cold?", "right_answer": "ice"}
                       for text in ("Ice is cold.", "Fire is hot.", "Snow is cold.")])
    saved = sample.make_sample(tmp_path, "halueval_qa_full", "data", n=3)
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(saved))
    monkeypatch.setenv("HCURE_LLM_BASE_URL", "configured-endpoint")
    monkeypatch.setenv("HCURE_LLM_MODEL", "fixture-model")
    validated = []
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: validated.append(args))
    client = Client()
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: client)
    monkeypatch.setattr(run_threeway, "ROOT", tmp_path)
    indices = []
    class Index(BM25):
        def __init__(self, passages):
            super().__init__(passages)
            indices.append(self)
    monkeypatch.setattr(run_threeway, "BM25", Index)
    args = ["--data-root", str(tmp_path), "--sample", str(sample_file), "--context", "all", "--limit", "1",
            "--evidence-unit", "both"]
    assert run_threeway.main(args) == 0
    assert validated == [("configured-endpoint", "fixture-model", 60)] * 2
    assert len(indices) == 1 and len(indices[0].passages) == 3
    assert client.rag_calls == 3 and client.closed_calls == 1
    assert (tmp_path / ".cache/threeway/fixture-model.jsonl").is_file()
    assert not (tmp_path / ".pytest_tmp").exists()
    files = sorted((tmp_path / "eval/results/threeway").glob("*.json"))
    assert len(files) == 3
    for file in files:
        value = json.loads(file.read_text())
        assert value["meta"]["n"] == 1 and value["meta"]["sample_n"] == 3
        assert value["meta"]["gate_model"] == value["meta"]["model"] == "fixture-model"
        assert value["rows"][0]["id"] == saved["ids"][0]
        assert value["meta"]["evidence_units"] == ["passage", "sentence"]
        run_threeway.validate_result(value)
    before = len(client.inputs)
    with pytest.raises(SystemExit):
        run_threeway.main(args)
    assert len(client.inputs) == before


def test_cli_rejects_pytest_cache_before_loading_data_or_creating_client(tmp_path, monkeypatch, capsys):
    created = []
    monkeypatch.setattr(run_threeway, "ROOT", tmp_path)
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: None)
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: created.append(args))
    with pytest.raises(SystemExit) as error:
        run_threeway.main(["--data-root", str(tmp_path), "--sample", str(tmp_path / "missing.json"),
            "--llm-model", "fixture-model", "--cache", str(tmp_path / ".pytest_tmp/answers.jsonl")])
    assert error.value.code == 2 and created == []
    assert "pytest가 지우는 폴더" in capsys.readouterr().err
    assert not (tmp_path / ".pytest_tmp").exists()


def test_cli_all_gate_setup_uses_fakes(tmp_path, monkeypatch):
    fixture(tmp_path, [{"knowledge": "Ice is cold.", "question": "What is cold?", "right_answer": "ice"}])
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(sample.make_sample(tmp_path, "halueval_qa_full", "data", n=1)))
    nli_dir = tmp_path / "fixture-nli"
    nli_dir.mkdir()
    def complete(messages):
        payload = json.loads(messages[-1]["content"])
        return ('{"answer":"ice","statement":"Ice is cold."}' if "question" in payload else
                '{"label":"SUPPORTED","evidence_id":1}' if "number" in str(payload) else "SUPPORTED")
    client, nli = Client(complete), Judge()
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: None)
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: client)
    monkeypatch.setattr(run_threeway, "NLIJudge", lambda *args: nli)
    assert run_threeway.main(["--data-root", str(tmp_path), "--sample", str(sample_file),
        "--context", "gold", "--gates", "structural,llm-raw,nli,consensus", "--evidence-unit", "both",
        "--nli-model-path", str(nli_dir), "--llm-model", "fixture-model", "--llm-base-url", "configured-endpoint",
        "--cache", str(tmp_path / "cache.jsonl"), "--output", str(tmp_path / "output.json")]) == 0
    value = json.loads((tmp_path / "output.json").read_text())
    assert value["meta"]["nli_model"] == "fixture-nli"
    assert all(record["verdict"] == "TRUE" for units in value["rows"][0]["gates"].values() for record in units.values())


@pytest.fixture
def gate_cli(tmp_path, monkeypatch):
    fixture(tmp_path, [{"knowledge": text, "question": "What is cold?", "right_answer": "ice"}
                       for text in ("Ice is cold.", "Ice is cold. Snow is white.")])
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(sample.make_sample(tmp_path, "halueval_qa_full", "data", n=1)))
    nli_dir = tmp_path / "fixture-nli"
    nli_dir.mkdir()
    nli = Judge()
    monkeypatch.setattr(run_threeway, "ROOT", tmp_path)
    monkeypatch.setattr(run_threeway, "NLIJudge", lambda *args: nli)
    return ["--data-root", str(tmp_path), "--sample", str(sample_file), "--context", "all", "--k", "1",
            "--gates", "structural,llm-raw,nli,consensus,condition", "--evidence-unit", "both",
            "--nli-model-path", str(nli_dir), "--llm-model", "fixture-generator",
            "--llm-base-url", "generation-endpoint", "--llm-timeout", "7"], nli


def generation_reply(messages):
    payload = json.loads(messages[-1]["content"])
    assert set(payload) in ({"question"}, {"question", "passages"})
    return '{"answer":"ice","statement":"Ice is cold."}'


def gate_reply(messages):
    payload = json.loads(messages[-1]["content"])
    if "proposed_answer" in payload:
        assert set(payload) == {"question", "proposed_answer", "passages"}
        assert payload["question"] == "What is cold?" and payload["proposed_answer"] == "ice"
        return '{"conditions":[{"text":"cold thing","supported":true}],"all_supported":true}'
    assert set(payload) == {"claim", "evidence"} and payload["claim"] == "Ice is cold."
    return '{"label":"SUPPORTED","evidence_id":1}' if isinstance(payload["evidence"][0], dict) else "SUPPORTED"


@pytest.mark.parametrize("separate_endpoint", [False, True])
def test_cli_gate_models_share_generation_cache_and_route_only_their_own_calls(
        gate_cli, tmp_path, monkeypatch, separate_endpoint):
    args, nli = gate_cli
    validated, created = [], []
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: validated.append(args))
    gate_endpoint = "gate-endpoint" if separate_endpoint else "generation-endpoint"
    clients = {}
    def create(endpoint, model, timeout):
        created.append((endpoint, model, timeout))
        return clients[model]
    monkeypatch.setattr(run_threeway, "create_llm_client", create)
    cache_file = tmp_path / ".cache/threeway/fixture-generator.jsonl"
    snapshots = {}
    for iteration, gate_model in enumerate(("fixture-gate", "fixture-other-gate")):
        generator, gate = Client(generation_reply), Client(gate_reply)
        clients.update({"fixture-generator": generator, gate_model: gate})
        run_args = [*args, "--gate-llm-model", gate_model, "--tag", f"gate_{iteration}"]
        if separate_endpoint:
            run_args.extend(["--gate-llm-base-url", gate_endpoint])
        assert run_threeway.main(run_args) == 0
        assert len(generator.inputs) == (4 if iteration == 0 else 0)
        assert len(gate.inputs) == 15  # raw + relation for both units, condition once per context.
        assert nli.model_calls == 12 * (iteration + 1)
        if iteration == 0:
            cache_before, gate_inputs = cache_file.read_bytes(), gate.inputs
        else:
            assert cache_file.read_bytes() == cache_before and gate.inputs == gate_inputs
        assert validated[-2:] == created[-2:] == [
            ("generation-endpoint", "fixture-generator", 7), (gate_endpoint, gate_model, 7)]
        for context in threeway_core.CONTEXTS:
            file = tmp_path / "eval/results/threeway" / (
                f"fixture-generator_halueval_qa_full_{context}_k1_gate_{iteration}.json")
            serialized = file.read_text()
            value = json.loads(serialized)
            run_threeway.validate_result(value)
            assert value["meta"]["model"] == "fixture-generator" and value["meta"]["gate_model"] == gate_model
            assert "generation-endpoint" not in serialized and "gate-endpoint" not in serialized
            row = value["rows"][0]
            for arm in ("closed", "rag"):
                assert row[arm]["cache_hit"] is bool(iteration)
                assert row[arm]["model_calls"] == (0 if iteration else 1)
                if iteration:
                    assert row[arm]["elapsed_seconds"] == 0
            assert all(record["verdict"] == "TRUE" for name, units in row["gates"].items()
                       if name != "structural" for record in units.values())
            assert row["gates"]["structural"]["passage"]["model_calls"] == 0
            if iteration == 0:
                snapshots[context] = file.read_bytes()
            else:
                first = file.with_name(file.name.replace("gate_1", "gate_0"))
                assert first.read_bytes() == snapshots[context]
    assert len(cache_file.read_text().splitlines()) == 4


@pytest.mark.parametrize("override", ["omitted", "same", "endpoint_only"])
def test_cli_gate_option_defaults_preserve_shared_client_or_inherit_generation_model(
        gate_cli, tmp_path, monkeypatch, override):
    args, _ = gate_cli
    validated, created = [], []
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: validated.append(args))
    def complete(messages):
        payload = json.loads(messages[-1]["content"])
        return (gate_reply(messages) if "claim" in payload or "proposed_answer" in payload else
                generation_reply(messages))
    generator, gate = Client(complete), Client(gate_reply)
    def create(endpoint, model, timeout):
        created.append((endpoint, model, timeout))
        return gate if endpoint == "gate-endpoint" else generator
    monkeypatch.setattr(run_threeway, "create_llm_client", create)
    if override == "same":
        args.extend(["--gate-llm-model", "fixture-generator", "--gate-llm-base-url", "generation-endpoint"])
    elif override == "endpoint_only":
        args.extend(["--gate-llm-base-url", "gate-endpoint"])
    assert run_threeway.main(args) == 0
    expected = [("generation-endpoint", "fixture-generator", 7)]
    assert created == expected + ([("gate-endpoint", "fixture-generator", 7)] if override == "endpoint_only" else [])
    assert validated == [expected[0], ("gate-endpoint" if override == "endpoint_only" else
                                      "generation-endpoint", "fixture-generator", 7)]
    assert len(generator.inputs) == (4 if override == "endpoint_only" else 19)
    assert len(gate.inputs) == (15 if override == "endpoint_only" else 0)
    for context in threeway_core.CONTEXTS:
        file = tmp_path / "eval/results/threeway" / f"fixture-generator_halueval_qa_full_{context}_k1.json"
        value = json.loads(file.read_text())
        assert value["meta"]["gate_model"] == value["meta"]["model"] == "fixture-generator"
        assert all(record["verdict"] == "TRUE" for name, units in value["rows"][0]["gates"].items()
                   if name != "structural" for record in units.values())


@pytest.mark.parametrize("option,value", [
    ("--gate-llm-model", ""), ("--gate-llm-model", " "), ("--gate-llm-model", "/private/model"),
    ("--gate-llm-model", "scheme://model"), ("--gate-llm-model", "model\nvalue"),
    ("--gate-llm-base-url", ""), ("--gate-llm-base-url", "invalid-endpoint"),
    ("--gate-llm-base-url", "https://user:password@fixture.invalid/v1"),
    ("--gate-llm-base-url", "https://fixture.invalid/v1?secret=value")])
def test_cli_rejects_invalid_gate_options_before_data_or_clients(tmp_path, monkeypatch, capsys, option, value):
    def forbidden(*args):
        pytest.fail("Invalid gate options must fail before data loading or client creation")
    monkeypatch.setattr(run_threeway, "load_sample", forbidden)
    monkeypatch.setattr(run_threeway, "create_llm_client", forbidden)
    with pytest.raises(SystemExit) as error:
        run_threeway.main(["--data-root", str(tmp_path), "--sample", str(tmp_path / "missing.json"),
            "--llm-model", "fixture-generator", "--llm-base-url", "https://fixture.invalid/v1", option, value])
    assert error.value.code == 2
    assert ("llm-model" if option == "--gate-llm-model" else "llm-base-url") in capsys.readouterr().err


@pytest.mark.parametrize("gate_model", [None, "fixture-gate"])
def test_result_records_effective_gate_model(gate_model):
    value = result(gate_model=gate_model)
    assert value["meta"]["gate_model"] == ("fixture-model" if gate_model is None else gate_model)
    run_threeway.validate_result(value)


@pytest.mark.parametrize("gate_model", [None, 0, "", " ", "/private/model", "scheme://model", "model\nvalue"])
def test_result_rejects_invalid_gate_model(gate_model):
    value = result()
    value["meta"]["gate_model"] = gate_model
    with pytest.raises(ValueError, match="public identifier"):
        run_threeway.validate_result(value)


def test_result_accepts_legacy_metadata_without_mutating_it():
    value = result()
    del value["meta"]["gate_model"]
    before = copy.deepcopy(value)
    run_threeway.validate_result(value)
    assert value == before


def test_cli_help_without_optional_libraries():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    code = "import sys; sys.modules.update({n:None for n in ('torch','transformers','pyarrow')}); from eval.external.run_threeway import main; main(['--help'])"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert process.returncode == 0, process.stderr
    assert "--gates" in process.stdout and "--cache" in process.stdout
    assert "--gate-llm-model" in process.stdout and "--gate-llm-base-url" in process.stdout


@pytest.mark.parametrize("evidence_units", [("passage",), ("sentence",), ("passage", "sentence"),
                                           ("sentence", "passage")])
@pytest.mark.parametrize("supported", [True, False])
def test_condition_uses_question_answer_and_passages_once(evidence_units, supported):
    raw = json.dumps({"conditions": [{"text": "private condition", "supported": supported}],
                      "all_supported": supported})
    client = Client([raw])
    judge = QuestionConditionJudge(client)
    passage = "Ice is cold. Fire is hot."
    rows = evaluate([item(knowledge=passage)], gates={"condition": judge},
                    evidence_units=evidence_units)["gold"]
    payload = json.loads(client.inputs[0][-1]["content"])
    assert payload == {"question": "What is cold?", "proposed_answer": "ice",
                       "passages": [{"number": 1, "text": passage}]}
    assert "statement" not in payload and judge.model_calls == len(client.inputs) == 1
    record = rows[0]["gates"]["condition"]["passage"]
    assert record["verdict"] == ("TRUE" if supported else "UNKNOWN")
    assert record["classification"] == ("correct" if supported else "gate_withheld_correct")
    assert record["reason_codes"] == ["conditions_supported" if supported else "condition_unsupported"]
    assert record["model_calls"] == 1 and record["elapsed_seconds"] > 0
    if "sentence" in evidence_units:
        assert rows[0]["gates"]["condition"]["sentence"] == {
            **record, "model_calls": 0, "elapsed_seconds": 0.0}
    value = run_threeway.build_result(rows, model="fixture-model", context="gold", k=3,
        sample={"n": 1, "seed": 13}, sample_file="sample.json", gates=("condition",),
        evidence_units=evidence_units)
    run_threeway.validate_result(value)
    metrics = value["metrics"]["rag+gate"]["condition"]
    assert metrics["passage"]["gate_model_calls_per_question"] == 1
    assert sum(m["gate_seconds_per_question"] for m in metrics.values()) == record["elapsed_seconds"]
    assert sum(m["gate_model_calls_per_question"] for m in metrics.values()) == 1
    serialized = json.dumps(value)
    for private in ("What is cold?", passage, "private condition", raw, '"answer":', '"statement":'):
        assert private not in serialized


def test_condition_receives_answer_even_when_statement_differs_and_shares_context():
    dataset = [item(), item(1, knowledge="Fire is hot.")]
    condition_client = Client(['{"conditions":[{"text":"x","supported":true}],"all_supported":true}'] * 2)
    judge = QuestionConditionJudge(condition_client)
    generation = Client(lambda _: '{"answer":"ice","statement":"A different assertion."}')
    other = Judge()
    evaluate(dataset, client=generation, contexts=("retrieved",), k=2,
             gates={"condition": judge, "nli": other}, evidence_units=("passage", "sentence"))
    assert generation.rag_calls == generation.closed_calls == 2 and judge.model_calls == 2
    assert all(claim.text == "A different assertion." for claim, _ in other.inputs)
    generated = [json.loads(messages[-1]["content"]) for messages in generation.inputs
                 if "passages" in json.loads(messages[-1]["content"])]
    for sent, messages in zip(generated, condition_client.inputs):
        received = json.loads(messages[-1]["content"])
        assert received == {**sent, "proposed_answer": "ice"}


@pytest.mark.parametrize("raw", ['{"answer":"UNKNOWN","statement":""}',
                                 '{"answer":"","statement":""}', "malformed generation",
                                 TimeoutError("private generation error")])
def test_condition_model_abstention_skips_call_and_copy_cost(raw):
    client = Client([RuntimeError("must not call")])
    judge = QuestionConditionJudge(client)
    rows = evaluate(client=Client([raw, raw]), gates={"condition": judge},
                    evidence_units=("passage", "sentence"))["gold"]
    assert not client.inputs and judge.model_calls == 0
    for record in rows[0]["gates"]["condition"].values():
        assert record == {"classification": "model_abstain", "verdict": "UNKNOWN", "reason_codes": [],
                          "model_calls": 0, "elapsed_seconds": 0.0, "skipped": True,
                          "model_error": False, "format_error": False}


@pytest.mark.parametrize("raw,code", [("private malformed reply", "judge_format_error"),
                                    (TimeoutError("private error"), "judge_request_error")])
def test_condition_error_diagnostics_are_copied_without_raw_text(raw, code):
    judge = QuestionConditionJudge(Client([raw]))
    rows = evaluate(gates={"condition": judge}, evidence_units=("passage", "sentence"))["gold"]
    records = rows[0]["gates"]["condition"]
    assert records["passage"]["verdict"] == "UNKNOWN" and records["passage"]["model_error"]
    assert records["passage"]["reason_codes"] == [code]
    assert records["passage"]["format_error"] == (code == "judge_format_error")
    assert records["sentence"] == {**records["passage"], "model_calls": 0, "elapsed_seconds": 0.0}
    assert "private" not in json.dumps(rows)


def test_condition_prompt_hash_is_present_only_when_selected():
    hashes = run_threeway.prompt_hashes(("condition",))
    assert hashes.pop("condition") == threeway_core.digest(
        QuestionConditionJudge(None).prompt)
    assert hashes == run_threeway.prompt_hashes()


@pytest.mark.parametrize("mutation", ["missing_hash", "unexpected_hash", "false", "copy_calls",
                                     "copy_time", "copy_codes", "raw_condition"])
def test_condition_result_validation_rejects_invalid_hash_verdict_copy_or_raw(mutation):
    judge = QuestionConditionJudge(Client(['{"conditions":[{"text":"x","supported":false}],"all_supported":false}']))
    rows = evaluate(gates={"condition": judge}, evidence_units=("passage", "sentence"))["gold"]
    value = run_threeway.build_result(rows, model="fixture-model", context="gold", k=3,
        sample={"n": 1, "seed": 13}, sample_file="sample.json", gates=("condition",),
        evidence_units=("passage", "sentence"))
    records = value["rows"][0]["gates"]["condition"]
    if mutation == "missing_hash":
        del value["meta"]["prompt_hashes"]["condition"]
    elif mutation == "unexpected_hash":
        value = result()
        value["meta"]["prompt_hashes"]["condition"] = "0" * 64
    elif mutation == "false":
        for record in records.values():
            record["verdict"] = "FALSE"
    elif mutation == "raw_condition":
        records["passage"]["conditions"] = [{"text": "private condition", "supported": False}]
    else:
        records["sentence"][{"copy_calls": "model_calls", "copy_time": "elapsed_seconds",
                             "copy_codes": "reason_codes"}[mutation]] = (
            ["conditions_supported"] if mutation == "copy_codes" else 1)
    with pytest.raises(ValueError):
        run_threeway.validate_result(value)


def test_cli_condition_tag_preserves_original_and_refuses_overwrite(tmp_path, monkeypatch):
    fixture(tmp_path, [{"knowledge": text, "question": "What is cold?", "right_answer": "ice"}
                       for text in ("Ice is cold.", "Snow is cold.")])
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(sample.make_sample(tmp_path, "halueval_qa_full", "data", n=1)))
    condition_calls = []
    def complete(messages):
        payload = json.loads(messages[-1]["content"])
        if "proposed_answer" in payload:
            condition_calls.append(payload)
            return '{"conditions":[{"text":"private condition","supported":true}],"all_supported":true}'
        return '{"answer":"ice","statement":"Ice is cold."}'
    client = Client(complete)
    monkeypatch.setattr(run_threeway, "ROOT", tmp_path)
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: None)
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: client)
    original = tmp_path / "eval/results/threeway/fixture-model_halueval_qa_full_gold_k3.json"
    original.parent.mkdir(parents=True)
    original.write_text("existing result")
    args = ["--data-root", str(tmp_path), "--sample", str(sample_file), "--context", "all",
            "--gates", "condition", "--tag", "cond_A-2", "--evidence-unit", "both",
            "--llm-model", "fixture-model"]
    assert run_threeway.main(args) == 0 and len(condition_calls) == 3
    assert original.read_text() == "existing result"
    for context in threeway_core.CONTEXTS:
        file = original.with_name(f"fixture-model_halueval_qa_full_{context}_k3_cond_A-2.json")
        value = json.loads(file.read_text())
        run_threeway.validate_result(value)
        assert "condition" in value["meta"]["prompt_hashes"]
        assert "private condition" not in file.read_text() and str(tmp_path) not in file.read_text()
    before = len(client.inputs)
    with pytest.raises(SystemExit):
        run_threeway.main(args)
    assert len(client.inputs) == before
    args[args.index("--tag") + 1] = "cond_B"
    assert run_threeway.main(args) == 0
    assert len(condition_calls) == 6
    assert client.closed_calls == 1


@pytest.mark.parametrize("tag", ["", "../escape", "bad/tag", "bad tag", "한글", "a.b", "a\nb", "a\\b"])
def test_cli_invalid_tag_rejected_before_data_or_client(tmp_path, monkeypatch, tag):
    def forbidden(*args):
        pytest.fail("Invalid tags must fail before data loading or client creation")
    monkeypatch.setattr(run_threeway, "load_sample", forbidden)
    monkeypatch.setattr(run_threeway, "create_llm_client", forbidden)
    with pytest.raises(SystemExit) as error:
        run_threeway.main(["--data-root", str(tmp_path), "--sample", str(tmp_path / "missing.json"),
                           "--tag", tag, "--llm-model", "fixture-model"])
    assert error.value.code == 2


def test_condition_missing_evidence_never_calls_model_and_keeps_unknown():
    client = Client([RuntimeError("must not call")])
    judge = QuestionConditionJudge(client)
    rows = evaluate(gates={"condition": judge}, contexts=("missing",),
                    evidence_units=("passage", "sentence"))["missing"]
    record = rows[0]["gates"]["condition"]["passage"]
    assert record["verdict"] == "UNKNOWN" and record["reason_codes"] == ["no_evidence"]
    assert record["model_calls"] == judge.model_calls == 0 and not client.inputs
    assert record["classification"] == "gate_withheld_correct" and not record["model_error"]
    assert rows[0]["gates"]["condition"]["sentence"] == {
        **record, "model_calls": 0, "elapsed_seconds": 0.0}

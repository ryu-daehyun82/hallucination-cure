"""Private gate response caching with offline clients and deterministic clocks."""
import copy
import json

import pytest

from hallucination_cure import Claim, Evidence, QuestionConditionJudge, QuestionDerivationJudge, Verdict
from eval.external import adapters, run_threeway, sample, threeway_core
from eval.external.threeway_core import BM25, GateCacheClient, RawGate, evaluate_rows, run_gate


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    def complete(self, messages, **options):
        self.inputs.append((copy.deepcopy(messages), options))
        raw = next(self.responses)
        if isinstance(raw, Exception):
            raise raw
        return raw


@pytest.fixture(autouse=True)
def private_path_root(tmp_path, monkeypatch):
    monkeypatch.setattr(threeway_core, "PYTEST_TMP", tmp_path / "deletion-root")


MESSAGES = [{"role": "system", "content": "private prompt"},
            {"role": "user", "content": "private question and passage"}]


def test_gate_cache_reloads_raw_text_and_only_appends_keys_and_responses(tmp_path):
    file = tmp_path / "gates.jsonl"
    raw = 'Prose.\n```json\n{"same":true}\n```'
    client = Client(raw)
    cache = GateCacheClient(client, "fixture-gate", file)
    assert cache.complete(MESSAGES, temperature=0, max_tokens=8) == raw
    before = file.read_bytes()
    cached_client = Client()
    cached = GateCacheClient(cached_client, "fixture-gate", file)
    assert cached.complete(MESSAGES, max_tokens=8, temperature=0) == raw
    assert len(client.inputs) == 1 and not cached_client.inputs
    assert cache.hits == 0 and cached.hits == 1 and file.read_bytes() == before
    record = json.loads(before)
    assert record == {"key": threeway_core.digest(json.dumps(
        ["fixture-gate", MESSAGES, {"temperature": 0, "max_tokens": 8}],
        sort_keys=True, ensure_ascii=False)), "response": raw}
    assert "private" not in before.decode()


@pytest.mark.parametrize("change", ["model", "system", "user", "role", "options", "order"])
def test_gate_cache_key_includes_model_all_messages_and_options(tmp_path, change):
    file = tmp_path / "gates.jsonl"
    client = Client("first", "changed")
    cache = GateCacheClient(client, "fixture-gate", file)
    assert cache.complete(MESSAGES, temperature=0) == "first"
    messages, options = copy.deepcopy(MESSAGES), {"temperature": 0}
    if change == "model":
        cache = GateCacheClient(client, "fixture-other-gate", file)
    elif change in {"system", "user"}:
        messages[0 if change == "system" else 1]["content"] += " changed"
    elif change == "role":
        messages[1]["role"] = "assistant"
    elif change == "order":
        messages.reverse()
    else:
        options["max_tokens"] = 8
    assert cache.complete(messages, **options) == "changed"
    assert len(client.inputs) == 2 and cache.hits == 0
    assert len(file.read_text().splitlines()) == 2


@pytest.mark.parametrize("error", [TimeoutError("private"), RuntimeError("private"), TypeError("private")])
def test_gate_cache_does_not_store_request_exceptions(tmp_path, error):
    file = tmp_path / "gates.jsonl"
    client = Client(error, "success")
    cache = GateCacheClient(client, "fixture-gate", file)
    with pytest.raises(type(error)):
        cache.complete(MESSAGES)
    assert not file.exists() and not cache.entries and cache.hits == 0
    assert cache.complete(MESSAGES) == "success"
    assert cache.complete(MESSAGES) == "success"
    assert len(client.inputs) == 2 and cache.hits == 1
    assert "private" not in file.read_text()


def test_non_text_response_is_not_cached(tmp_path):
    file = tmp_path / "gates.jsonl"
    cache = GateCacheClient(Client(None), "fixture-gate", file)
    assert cache.complete(MESSAGES) is None
    assert not file.exists() and not cache.entries


def test_broken_cache_lines_ignored_last_valid_duplicate_wins_and_partial_tail_survives(tmp_path):
    file = tmp_path / "gates.jsonl"
    client = Client("first", "second")
    cache = GateCacheClient(client, "fixture-gate", file)
    cache.complete(MESSAGES)
    first = file.read_bytes()
    record = json.loads(first)
    last = json.dumps({**record, "response": "last valid"}).encode() + b"\n"
    broken = [b"broken\n", b"[]\n", b"null\n", b"\xff\n",
              b'{"key":1,"response":"bad"}\n', b'{"key":"bad","response":"bad"}\n',
              json.dumps({**record, "extra": "bad"}).encode() + b"\n",
              json.dumps({**record, "response": False}).encode() + b"\n"]
    before = first + b"".join(broken) + last + b'{"key":"partial'
    file.write_bytes(before)
    cache = GateCacheClient(client, "fixture-gate", file)
    assert cache.complete(MESSAGES) == "last valid"
    assert len(client.inputs) == 1 and cache.hits == 1
    assert cache.complete(MESSAGES, temperature=1) == "second"
    assert file.read_bytes().startswith(before)
    reloaded = GateCacheClient(Client(), "fixture-gate", file)
    assert reloaded.complete(MESSAGES) == "last valid"
    assert reloaded.complete(MESSAGES, temperature=1) == "second"


@pytest.mark.parametrize("kind", ["pytest", "pytest_symlink", "results"])
def test_gate_cache_rejects_generation_cache_forbidden_paths(tmp_path, kind):
    if kind == "results":
        file = tmp_path / "results/gates.jsonl"
    else:
        root = tmp_path / "deletion-root"
        if kind == "pytest_symlink":
            root.mkdir()
            link = tmp_path / "link"
            link.symlink_to(root, target_is_directory=True)
            root = link
        file = root / "gates.jsonl"
    with pytest.raises(ValueError):
        GateCacheClient(Client(), "fixture-gate", file)
    assert not file.exists()


def cli_fixture(tmp_path, monkeypatch):
    source = tmp_path / adapters.QA_DATASETS[run_threeway.DATASET][0] / "data.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps([{"question": "What is cold?", "knowledge": "Ice is cold. Snow is white.",
                                   "right_answer": "ice"}]))
    sample_file = tmp_path / "sample.json"
    sample_file.write_text(json.dumps(sample.make_sample(tmp_path, run_threeway.DATASET,
                                                        run_threeway.SPLIT, n=1)))
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: None)
    monkeypatch.setattr(threeway_core, "perf_counter", lambda: 0.0)
    return ["--data-root", str(tmp_path), "--sample", str(sample_file), "--context", "gold",
            "--llm-base-url", "fixture-endpoint", "--llm-model", "fixture-generator",
            "--gate-llm-model", "fixture-gate", "--cache", str(tmp_path / "generation.jsonl")]


class NLI:
    name = "nli"
    model_calls = 0

    def judge(self, claim, evidences):
        return Verdict.TRUE, evidences[0], {"model_calls": 0, "reason_codes": []}


DERIVED = json.dumps({"asked_for": "cold material", "steps": [
    {"finding": "material", "passage": 1, "quote": "missing quotation"}],
    "comparison": None, "final_answer": "frozen water"})


@pytest.mark.parametrize("gate,responses,calls", [
    ("llm-raw", ["SUPPORTED"], 1),
    ("consensus", ['{"label":"SUPPORTED","evidence_id":1}'], 1),
    ("condition", ['{"conditions":[{"text":"cold material","supported":true}],"all_supported":true}'], 1),
    ("derivation", [DERIVED, '{"same":true}'], 2),
])
def test_cli_all_llm_gates_cache_raw_responses_and_preserve_rows(tmp_path, monkeypatch, gate, responses, calls):
    args = cli_fixture(tmp_path, monkeypatch) + ["--gates", gate, "--evidence-unit", "both"]
    if gate == "consensus":
        model_dir = tmp_path / "local-nli"
        model_dir.mkdir()
        monkeypatch.setattr(run_threeway, "NLIJudge", lambda *args: NLI())
        args += ["--nli-model-path", str(model_dir)]
    generator = Client(*['{"answer":"ice","statement":"Ice is cold."}'] * 2)
    clients = {"fixture-generator": generator}
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda endpoint, model, timeout: clients[model])
    outputs, request_counts = [], []
    gate_file = tmp_path / "gate.jsonl"
    for mode in ("omitted", "cold", "warm", "omitted_again", "other_model"):
        clients["fixture-gate"] = Client(*(responses * 2))
        extra = [] if mode.startswith("omitted") else ["--gate-cache", str(gate_file)]
        if mode == "other_model":
            clients["fixture-other-gate"] = Client(*(responses * 2))
            extra += ["--gate-llm-model", "fixture-other-gate"]
        output = tmp_path / "public" / f"{mode}.json"
        assert run_threeway.main(args + extra + ["--output", str(output)]) == 0
        result = json.loads(output.read_text())
        run_threeway.validate_result(result)
        current = clients["fixture-other-gate" if mode == "other_model" else "fixture-gate"]
        request_counts.append(len(current.inputs))
        hits = result["meta"]["gate_cache_hits"]
        assert hits == (calls * (1 if gate in {"condition", "derivation"} else 2) if mode == "warm" else 0)
        if mode == "omitted":
            assert not gate_file.exists()
        records = result["rows"][0]["gates"][gate]
        assert records["passage"]["model_calls"] == calls
        if gate in {"condition", "derivation"}:
            assert records["sentence"]["model_calls"] == 0
        if gate == "derivation":
            assert records["passage"]["quote_count"] == records["passage"]["quote_missing"] == 1
            assert records["passage"]["string_agree"] is False
            assert records["passage"]["model_agree"] is True
            assert records["passage"]["reason_codes"] == ["quote_not_found"]
        for private in (str(gate_file), "fixture-endpoint", "missing quotation", "frozen water"):
            assert private not in output.read_text()
        outputs.append(result)
    assert request_counts[0] > 0 and request_counts[1] > 0 and request_counts[2] == 0
    assert request_counts[3] == request_counts[0] and request_counts[4] == request_counts[1]
    assert outputs[1]["rows"] == outputs[2]["rows"] == outputs[3]["rows"] == outputs[4]["rows"]
    assert outputs[0]["rows"][0]["gates"] == outputs[1]["rows"][0]["gates"]
    assert len(generator.inputs) == 2


def test_cli_quote_policy_switch_reuses_both_cached_derivation_calls(tmp_path, monkeypatch):
    args = cli_fixture(tmp_path, monkeypatch) + ["--gates", "derivation", "--evidence-unit", "sentence",
                                                "--gate-cache", str(tmp_path / "gates.jsonl")]
    generator = Client(*['{"answer":"ice","statement":"Ice is cold."}'] * 2)
    gate = Client(DERIVED, '{"same":true}')
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda endpoint, model, timeout:
                        generator if model == "fixture-generator" else gate)
    for require in (True, False):
        output = tmp_path / "public" / f"{require}.json"
        extra = [] if require else ["--derivation-no-require-quotes"]
        run_threeway.main(args + extra + ["--output", str(output)])
        result = json.loads(output.read_text())
        run_threeway.validate_result(result)
        assert result["meta"]["derivation_require_quotes"] is require
        assert result["meta"]["gate_cache_hits"] == (0 if require else 2)
        record = result["rows"][0]["gates"]["derivation"]["passage"]
        assert record["verdict"] == ("UNKNOWN" if require else "TRUE")
        assert record["reason_codes"] == ["quote_not_found" if require else "derivation_agrees"]
        assert record["model_calls"] == 2 and record["quote_missing"] == record["quote_count"] == 1
        assert record["string_agree"] is False and record["model_agree"] is True
    assert len(gate.inputs) == len(generator.inputs) == 2


def test_cached_malformed_response_preserves_format_error_and_logical_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(threeway_core, "perf_counter", lambda: 0.0)
    client = Client("malformed raw label")
    cache = GateCacheClient(client, "fixture-gate", tmp_path / "gates.jsonl")
    records = [run_gate(RawGate(cache), Claim("Ice is cold.", "en"),
                        [Evidence("one", "Ice is cold.", "fixture")]) for _ in range(2)]
    assert records[0] == records[1]
    assert records[0]["verdict"] == "UNKNOWN" and records[0]["format_error"]
    assert records[0]["model_calls"] == len(client.inputs) == cache.hits == 1


def test_derivation_retries_only_uncached_failed_equivalence_request(tmp_path):
    client = Client(DERIVED, TimeoutError("private timeout"), '{"same":true}')
    cache = GateCacheClient(client, "fixture-gate", tmp_path / "gates.jsonl")
    judge = QuestionDerivationJudge(cache)
    records = [judge.judge_answer("What is cold?", "ice", [Evidence("one", "Ice is cold.", "fixture")])
               for _ in range(3)]
    assert records[0][1]["reason_codes"] == ["judge_request_error"]
    assert records[1] == records[2]
    assert records[1][1]["reason_codes"] == ["quote_not_found"]
    assert all(meta["model_calls"] == 2 for _, meta in records)
    assert len(client.inputs) == cache.hits == 3
    assert len(cache.file.read_text().splitlines()) == 2


def test_gate_cache_hits_are_attributed_to_each_context_and_not_sentence_copies(tmp_path):
    dataset = [{"id": "data.json:0", "question": "What is cold?", "knowledge": "Ice is cold.",
                "right_answer": "ice"}]
    response = '{"conditions":[{"text":"cold","supported":true}],"all_supported":true}'
    client = Client(response)
    cache = GateCacheClient(client, "fixture-gate", tmp_path / "gates.jsonl")
    hits = {}
    rows = evaluate_rows(dataset, BM25(["Ice is cold."]), contexts=("gold", "retrieved", "missing"),
        client=Client(*['{"answer":"ice","statement":"Ice is cold."}'] * 4), model="fixture-generator",
        gates={"condition": QuestionConditionJudge(cache)}, evidence_units=("passage", "sentence"),
        gate_cache=cache, gate_cache_hits=hits)
    assert hits == {"gold": 0, "retrieved": 1, "missing": 0}
    assert len(client.inputs) == cache.hits == 1
    for context, records in rows.items():
        result = run_threeway.build_result(records, model="fixture-generator", context=context, k=3,
            sample={"n": 1, "seed": 13}, sample_file="sample.json", gates=("condition",),
            evidence_units=("passage", "sentence"), gate_cache_hits=hits[context])
        run_threeway.validate_result(result)


@pytest.mark.parametrize("kind", ["pytest", "pytest_symlink", "generation", "output", "results"])
def test_cli_rejects_unsafe_or_shared_gate_cache_before_any_model_calls(tmp_path, monkeypatch, kind):
    args = cli_fixture(tmp_path, monkeypatch)
    output = tmp_path / "public/run.json"
    if kind == "generation":
        gate_file = tmp_path / "generation.jsonl"
    elif kind == "output":
        gate_file = output
    elif kind == "results":
        gate_file = tmp_path / "results/gates.jsonl"
    else:
        root = tmp_path / "deletion-root"
        if kind == "pytest_symlink":
            root.mkdir()
            link = tmp_path / "linked"
            link.symlink_to(root, target_is_directory=True)
            root = link
        gate_file = root / "gates.jsonl"
    def forbidden(*args):
        pytest.fail("Invalid paths must be rejected before client creation")
    monkeypatch.setattr(run_threeway, "create_llm_client", forbidden)
    with pytest.raises(SystemExit):
        run_threeway.main(args + ["--gate-cache", str(gate_file), "--output", str(output)])
    assert not gate_file.exists() and not output.exists()

"""Offline QA adapters, retrieval and cache compatibility; JSON and fake clients only."""
import copy
import json

import pytest

from eval.external import adapters, rescore_threeway as rescore, run_threeway, sample, threeway_core as core


NEW_DATASETS = ("squad_v2", "korquad_v1")


@pytest.fixture(autouse=True)
def private_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "PYTEST_TMP", tmp_path / "simulated-deletion-root")


def source_record(identifier="shared-id", **overrides):
    return {"id": identifier, "title": "Unused title", "context": "Ice is cold.",
            "question": "What is cold?", "answers": {"text": ["frozen water", "ice", "ice"],
                                                       "answer_start": [0, 0, 0]}, **overrides}


def write_source(root, dataset, records):
    folder, splits, _ = adapters.QA_DATASETS[dataset]
    file = root / folder / (splits[0] + ".json")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return file


def write_sample(root, dataset, n):
    saved = sample.make_sample(root, dataset, adapters.QA_DATASETS[dataset][1][0], n=n)
    file = root / f"{dataset}_sample.json"
    file.write_text(json.dumps(saved), encoding="utf-8")
    return file, saved


class Client:
    def __init__(self, response):
        self.response, self.inputs = response, []

    def complete(self, messages, **options):
        self.inputs.append((messages, options))
        return self.response


@pytest.mark.parametrize("dataset", NEW_DATASETS)
def test_adapter_rows_empty_answers_ids_and_unlabeled_sample(tmp_path, dataset):
    records = [source_record(), source_record("unanswerable", answers={"text": [], "answer_start": []}),
               source_record("blank", answers={"text": ["", "  "], "answer_start": [0, 0]})]
    file = write_source(tmp_path, dataset, records)
    assert adapters.dataset_files(tmp_path, dataset, "validation") == [file]
    rows = adapters.load_rows(tmp_path, dataset, "validation")
    assert rows == [{"id": f"{dataset}:validation:shared-id", "knowledge": "Ice is cold.",
                     "question": "What is cold?", "right_answer": "frozen water",
                     "right_answers": ["frozen water", "ice"]}]
    assert adapters.adapt_record(dataset, records[0], split="validation") == rows[0]
    assert adapters.adapt_record(dataset, records[1]) is None
    assert adapters.load_rows(tmp_path, dataset, "validation", [rows[0]["id"]]) == rows
    saved = sample.make_sample(tmp_path, dataset, "validation", n=1)
    assert saved["source_count"] == saved["n"] == 1
    assert saved["source_label_distribution"] == saved["label_distribution"] == {"unlabeled": 1}
    with pytest.raises(ValueError, match="population"):
        sample.make_sample(tmp_path, dataset, "validation", n=2)
    with pytest.raises(ValueError, match="absent"):
        adapters.load_rows(tmp_path, dataset, "validation", [f"{dataset}:validation:unanswerable"])


@pytest.mark.parametrize("dataset", NEW_DATASETS)
def test_parquet_filename_dispatch_without_parquet_dependency(tmp_path, monkeypatch, dataset):
    folder = tmp_path / adapters.QA_DATASETS[dataset][0]
    folder.mkdir(parents=True)
    file = folder / "validation-00000-of-00001.parquet"
    file.touch()
    calls = []

    def read(path):
        calls.append(path)
        return [source_record()]

    monkeypatch.setattr(adapters, "read_parquet", read)
    assert adapters.load_rows(tmp_path, dataset, "validation")[0]["id"] == f"{dataset}:validation:shared-id"
    assert calls == [file]


@pytest.mark.parametrize("dataset", NEW_DATASETS)
def test_adapter_duplicate_ids_rejected(tmp_path, dataset):
    write_source(tmp_path, dataset, [source_record(), source_record()])
    with pytest.raises(ValueError, match="Duplicate dataset ID"):
        adapters.load_rows(tmp_path, dataset, "validation")


@pytest.mark.parametrize("dataset", NEW_DATASETS)
def test_sample_cli_accepts_new_datasets(tmp_path, dataset):
    write_source(tmp_path, dataset, [source_record()])
    output = tmp_path / "sample.json"
    assert sample.main(["--dataset", dataset, "--split", "validation", "--data-root", str(tmp_path),
                        "--n", "1", "--output", str(output)]) == 0
    saved = sample.load_sample(output, tmp_path, dataset, "validation")
    assert saved["ids"] == [f"{dataset}:validation:shared-id"]
    assert saved["label_distribution"] == {"unlabeled": 1}


def test_dataset_namespaces_separate_identical_requests_and_generation_keys(tmp_path):
    rows, requests = [], []
    for dataset in NEW_DATASETS:
        write_source(tmp_path, dataset, [source_record()])
        row = adapters.load_rows(tmp_path, dataset, "validation")[0]
        rows.append(row)
        requests.append(core.generation_request(row, [], condition="closed", k=3,
                                                model="fixture-generator", prompt="fixture prompt"))
    assert rows[0]["id"] != rows[1]["id"]
    assert requests[0][0] != requests[1][0]
    assert requests[0][1:] == requests[1][1:]


def legacy_row():
    return {"knowledge": "Ice is cold.", "question": "What is cold?", "right_answer": "ice",
            "hallucinated_answer": {"unused": True}}


def test_halueval_fixed_row_bytes_retrieval_and_generation_cache_keys(tmp_path):
    write_source(tmp_path, "halueval_qa_full", [legacy_row()])
    rows = adapters.load_rows(tmp_path, "halueval_qa_full", "data")
    assert json.dumps(rows, ensure_ascii=False).encode() == (
        b'[{"id": "data.json:0", "question": "What is cold?", "knowledge": "Ice is cold.", '
        b'"right_answer": "ice"}]')
    index = core.BM25(["Ice is cold.", "Fire is hot.", "Ice is cold.", "Snow is cold.", "Cold ice ice."])
    assert index.passages == ("Ice is cold.", "Fire is hot.", "Snow is cold.", "Cold ice ice.")
    assert index.search(rows[0]["question"], 4) == [
        "Ice is cold.", "Snow is cold.", "Fire is hot.", "Cold ice ice."]
    assert index.context(rows[0], "missing", 4) == ["Snow is cold.", "Fire is hot.", "Cold ice ice."]
    expected_keys = {
        "closed": "044bc90a592c74839ef37c1463fb3414ff810b85ebec6865243b82d0c149b8bb",
        "gold": "f559d6156871a7737bef7fd0452f82c3612215dd1abe95ddcefd286a3f168654",
        "retrieved": "acf29d2b18fe642bd9774199ff9c3cda8085c9204c5d5804622680bf57e20ea1",
        "missing": "6bd966259d259485b0dfaef2b38c887478167df5e6ca1a95bdd1a350382d49b2",
    }
    for condition, expected in expected_keys.items():
        passages = [] if condition == "closed" else index.context(rows[0], condition, 3)
        prompt = (core.PROMPTS / ("answer_closed.txt" if condition == "closed" else "answer_rag.txt")).read_text()
        assert core.generation_request(rows[0], passages, condition=condition, k=3,
                                       model="fixture-generator", prompt=prompt)[0] == expected


@pytest.mark.parametrize("dataset", NEW_DATASETS)
def test_new_corpus_deduplicates_shared_context_and_missing_excludes_it(tmp_path, dataset):
    write_source(tmp_path, dataset, [source_record(), source_record("second-question"),
                 source_record("other", context="Fire is hot."),
                 source_record("no-answer", context="Excluded paragraph.", answers={"text": []})])
    corpus = adapters.load_rows(tmp_path, dataset, "validation")
    index = core.BM25((row["knowledge"] for row in corpus), language=adapters.QA_DATASETS[dataset][2])
    assert index.passages == ("Ice is cold.", "Fire is hot.")
    for row in corpus[:2]:
        assert index.context(row, "missing", 20) == ["Fire is hot."]


def test_korean_bigrams_find_words_with_particles_and_english_tokens_stay_fixed():
    assert core.tokens("The ICE-42, 한글 café!") == ["the", "ice", "42", "caf"]
    assert core.tokens("The ICE-42, 한글 café!", "en") == ["the", "ice", "42", "caf"]
    assert core.tokens("서울에는 ICE 42", "ko") == ["서울에는", "ice", "42", "서울", "울에", "에는"]
    passages = ["부산은 항구 도시다.", "서울에는 궁궐이 있다."]
    assert core.BM25(passages).search("서울의 궁궐은?", 1) == passages[:1]
    assert core.BM25(passages, language="ko").search("서울의 궁궐은?", 1) == passages[1:]
    assert "울에" not in core.tokens("서울 에는", "ko")


@pytest.mark.parametrize("text,english,korean", [
    ("「서울」", "「서울」", "서울"), ("‘얼음’。", "‘얼음’。", "얼음"),
    ("The, A! AN? Rock-and-roll.", "rockandroll", "rockandroll"),
])
def test_language_specific_normalization(text, english, korean):
    assert core.normalize_answer(text) == core.normalize_answer(text, "en") == english
    assert core.normalize_answer(text, "ko") == korean


@pytest.mark.parametrize("answer,references,language,expected", [
    ("ice", ["frozen water", "ice"], "en", "correct"),
    ("steam", ["frozen water", "ice"], "en", "wrong"),
    ("UNKNOWN", ["frozen water", "ice"], "en", "model_abstain"),
    ("「얼음」", ["고체 물", "얼음"], "ko", "correct"),
    ("「얼음」", ["고체 물", "얼음"], "en", "wrong"),
    ("no indeed", ["yes", "no"], "en", "correct"),
])
def test_any_reference_scores_correct(answer, references, language, expected):
    assert core.score_answer(answer, references, language=language) == expected


@pytest.mark.parametrize("references", [None, ["ice"]])
def test_equivalence_single_reference_fixed_legacy_cache_key(tmp_path, references):
    item = {"id": "data.json:0", **legacy_row()}
    if references is not None:
        item["right_answers"] = references
    client = Client('{"equivalent":true}')
    cache = rescore.GradeCache(tmp_path / ".cache/grades.jsonl")
    prompt = (core.PROMPTS / "grade_equivalence.txt").read_text()
    grade = rescore.grade_answer(item, "frozen water", client=client, model="fixture-grader",
                                prompt=prompt, cache=cache)
    assert grade["key"] == "02a6e50b915208134b9abe5d28138e7688e80e77a7760210dcd5e3ac33965b2b"
    assert json.loads(client.inputs[0][0][-1]["content"])["right_answer"] == "ice"
    assert rescore.grade_answer(item, "frozen water", client=client, model="fixture-grader",
                                prompt=prompt, cache=cache) == grade
    assert len(client.inputs) == 1


@pytest.mark.parametrize("dataset", NEW_DATASETS)
def test_new_dataset_full_cli_default_names_and_rescore_restore(tmp_path, monkeypatch, dataset):
    korean = dataset == "korquad_v1"
    references = ["고체 물", "얼음"] if korean else ["frozen water", "ice"]
    context = "서울에는 얼음이 있다." if korean else "Ice is cold."
    records = [source_record(context=context, answers={"text": references}),
               source_record("second", context=context, answers={"text": references}),
               source_record("other", context="Other paragraph.", answers={"text": references}),
               source_record("unanswerable", context="Excluded paragraph.", answers={"text": []})]
    write_source(tmp_path, dataset, records)
    sample_file, saved = write_sample(tmp_path, dataset, 3)
    monkeypatch.setattr(run_threeway, "ROOT", tmp_path)
    monkeypatch.setattr(rescore, "ROOT", tmp_path)
    monkeypatch.setattr(core, "perf_counter", lambda: 0.0)
    for module in (run_threeway, rescore):
        monkeypatch.setattr(module, "validate_llm_options", lambda *args: None)
    monkeypatch.setenv("HCURE_LLM_MODEL", "fixture-generator")
    monkeypatch.setenv("HCURE_LLM_BASE_URL", "fixture-endpoint")
    answer = "「얼음」" if korean else "ice"
    generation = Client(json.dumps({"answer": answer, "statement": "Fixture statement."}))
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: generation)
    indices = []

    class Index(core.BM25):
        def __init__(self, passages, **kwargs):
            super().__init__(passages, **kwargs)
            indices.append(self)

    monkeypatch.setattr(run_threeway, "BM25", Index)
    args = ["--dataset", dataset, "--data-root", str(tmp_path), "--sample", str(sample_file), "--limit", "1"]
    assert run_threeway.main(args) == 0
    assert len(generation.inputs) == 4  # Closed once, RAG in each of three conditions.
    assert len(indices) == 1 and indices[0].passages == (context, "Other paragraph.")
    assert indices[0].language == ("ko" if korean else "en")
    cache = tmp_path / ".cache/threeway/fixture-generator.jsonl"
    grader = Client('{"equivalent":true}')
    monkeypatch.setattr(rescore, "create_llm_client", lambda *args: grader)
    files = []
    for condition in core.CONTEXTS:
        file = tmp_path / "eval/results/threeway" / f"fixture-generator_{dataset}_{condition}_k3.json"
        files.append(file)
        result = json.loads(file.read_text())
        assert (result["meta"]["dataset"], result["meta"]["split"], result["meta"]["language"]) == (
            dataset, "validation", "ko" if korean else "en")
        assert result["meta"]["sample_n"] == 3 and result["meta"]["n"] == 1
        assert result["rows"][0]["id"] == saved["ids"][0]
        assert result["rows"][0]["closed"]["classification"] == result["rows"][0]["rag"]["classification"] == "correct"
        run_threeway.validate_result(result)
    assert rescore.main(["--result", *map(str, files), "--data-root", str(tmp_path),
                         "--sample", str(sample_file), "--cache", str(cache),
                         "--grader-base-url", "fixture-endpoint", "--grader-model", "fixture-grader"]) == 0
    assert not grader.inputs and len(generation.inputs) == 4
    for file in files:
        run_threeway.validate_result(json.loads(file.with_name(file.stem + "_graded.json").read_text()))


def test_omitted_dataset_matches_explicit_legacy_cli_bytes_and_fixed_meta(tmp_path, monkeypatch):
    write_source(tmp_path, "halueval_qa_full", [legacy_row()])
    sample_file, saved = write_sample(tmp_path, "halueval_qa_full", 1)
    monkeypatch.setattr(run_threeway, "ROOT", tmp_path)
    monkeypatch.setattr(core, "perf_counter", lambda: 0.0)
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: None)
    client = Client('{"answer":"ice","statement":"Ice is cold."}')
    monkeypatch.setattr(run_threeway, "create_llm_client", lambda *args: client)
    args = ["--data-root", str(tmp_path), "--sample", str(sample_file), "--context", "gold",
            "--llm-model", "fixture-generator", "--llm-base-url", "fixture-endpoint"]
    assert run_threeway.main(args + ["--cache", str(tmp_path / ".cache/default.jsonl")]) == 0
    default = tmp_path / "eval/results/threeway/fixture-generator_halueval_qa_full_gold_k3.json"
    explicit = tmp_path / "explicit.json"
    assert run_threeway.main(args + ["--dataset", "halueval_qa_full", "--split", "data",
                                    "--cache", str(tmp_path / ".cache/explicit.jsonl"),
                                    "--output", str(explicit)]) == 0
    assert default.read_bytes() == explicit.read_bytes()
    result = json.loads(default.read_text())
    assert result["meta"] == {
        "schema_version": 1, "dataset": "halueval_qa_full", "split": "data",
        "sample_file": sample_file.name, "sample_n": 1, "n": 1, "seed": 13, "k": 3,
        "context": "gold", "model": "fixture-generator", "gate_model": "fixture-generator",
        "gate_cache_hits": 0, "derivation_require_quotes": True, "derivation_structured_output": False, "nli_model": None,
        "nli_threshold": .5, "prompt_hashes": run_threeway.prompt_hashes(),
        "tool_version": run_threeway.cure_version, "gates": ["structural"], "evidence_units": ["passage"]}
    assert "language" not in result["meta"]
    run_threeway.validate_result(result)
    assert saved["dataset"] == "halueval_qa_full"


@pytest.mark.parametrize("dataset,split,sample_dataset,sample_split", [
    ("squad_v2", None, "korquad_v1", "validation"),
    ("korquad_v1", "validation", "korquad_v1", "data"),
    (None, None, "squad_v2", "validation"),
    ("squad_v2", "data", "squad_v2", "validation"),
])
def test_cli_dataset_split_mismatch_fails_before_client(tmp_path, monkeypatch, capsys,
                                                      dataset, split, sample_dataset, sample_split):
    file = tmp_path / "sample.json"
    file.write_text(json.dumps({"schema_version": 1, "dataset": sample_dataset, "split": sample_split}))
    monkeypatch.setattr(run_threeway, "ROOT", tmp_path)
    monkeypatch.setattr(run_threeway, "validate_llm_options", lambda *args: None)

    def forbidden(*args):
        pytest.fail("Mismatched sample must not create a client")

    monkeypatch.setattr(run_threeway, "create_llm_client", forbidden)
    args = ["--data-root", str(tmp_path), "--sample", str(file), "--context", "gold",
            "--llm-model", "fixture-generator", "--llm-base-url", "fixture-endpoint"]
    if dataset is not None:
        args += ["--dataset", dataset]
    if split is not None:
        args += ["--split", split]
    with pytest.raises(SystemExit) as exc:
        run_threeway.main(args)
    assert exc.value.code == 2
    assert "dataset/split" in capsys.readouterr().err


@pytest.mark.parametrize("dataset", NEW_DATASETS)
def test_multi_answer_equivalence_input_audit_and_wrong_answer_restore(tmp_path, dataset):
    write_source(tmp_path, dataset, [source_record()])
    sample_file, saved = write_sample(tmp_path, dataset, 1)
    corpus = adapters.load_rows(tmp_path, dataset, "validation")
    language = adapters.QA_DATASETS[dataset][2]
    cache = core.GenerationCache(tmp_path / ".cache/generation.jsonl")
    index = core.BM25((row["knowledge"] for row in corpus), language=language)
    generation = Client('{"answer":"solid H2O","statement":"Fixture statement."}')
    rows = core.evaluate_rows(corpus, index, client=generation, model="fixture-generator",
                              contexts=("gold",), cache=cache, language=language)["gold"]
    result = run_threeway.build_result(rows, model="fixture-generator", context="gold", k=3,
        sample=saved, sample_file=sample_file, gates=("structural",), evidence_units=("passage",))
    prompts = {arm: (core.PROMPTS / f"answer_{arm}.txt").read_text() for arm in ("closed", "rag")}
    restored = rescore.restore_answers(result, sample=saved, sample_file=sample_file,
        by_id={row["id"]: row for row in corpus}, index=index, cache=cache, prompts=prompts)
    grader, audit = Client('{"equivalent":true}'), []
    updated = rescore.rescore_result(result, restored, client=grader, grader_model="fixture-grader",
        prompt=(core.PROMPTS / "grade_equivalence.txt").read_text(),
        grade_cache=rescore.GradeCache(tmp_path / ".cache/grades.jsonl"), audit=audit)
    assert len(grader.inputs) == 1
    messages, _ = grader.inputs[0]
    assert messages[0]["content"] == (core.PROMPTS / "grade_equivalence.txt").read_text()
    assert json.loads(messages[-1]["content"])["right_answer"] == "frozen water | ice"
    assert len(audit) == 2 and all(row["right_answer"] == "frozen water | ice" for row in audit)
    assert updated["rows"][0]["closed"]["classification"] == "correct"
    assert updated["rows"][0]["rag"]["classification"] == "correct"
    bad_sample = {**saved, "dataset": "korquad_v1" if dataset == "squad_v2" else "squad_v2"}
    with pytest.raises(ValueError, match="sample do not match"):
        rescore.restore_answers(result, sample=bad_sample, sample_file=sample_file,
            by_id={row["id"]: row for row in corpus}, index=index, cache=cache, prompts=prompts)


@pytest.mark.parametrize("dataset", NEW_DATASETS)
@pytest.mark.parametrize("language", [None, "invalid"])
def test_new_results_require_matching_language(tmp_path, dataset, language):
    write_source(tmp_path, dataset, [source_record()])
    sample_file, saved = write_sample(tmp_path, dataset, 1)
    corpus = adapters.load_rows(tmp_path, dataset, "validation")
    rows = core.evaluate_rows(corpus, core.BM25([corpus[0]["knowledge"]]),
        client=Client('{"answer":"ice","statement":"Ice is cold."}'), model="fixture-generator",
        contexts=("gold",))["gold"]
    result = run_threeway.build_result(rows, model="fixture-generator", context="gold", k=3,
        sample=saved, sample_file=sample_file, gates=("structural",), evidence_units=("passage",))
    run_threeway.validate_result(result)
    invalid = copy.deepcopy(result)
    if language is None:
        del invalid["meta"]["language"]
    else:
        invalid["meta"]["language"] = language
    with pytest.raises(ValueError, match="language"):
        run_threeway.validate_result(invalid)

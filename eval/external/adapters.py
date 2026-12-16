"""Read local data files directly; never execute a dataset loader or fetch data."""

import hashlib
import json
from pathlib import Path

DATASETS = {
    "fever": ("copenlu__fever_gold_evidence", ("valid", "test"), "en"),
    "vitaminc": ("tals__vitaminc", ("dev", "test"), "en"),
    "kornli": ("kakaobrain__kor_nli/xnli", ("validation", "test"), "ko"),
    "klue_nli": ("klue__klue/nli", ("validation",), "ko"),
}
QA_DATASETS = {
    "halueval_qa_full": ("pminervini__HaluEval/qa", ("data",), "en"),
    "squad_v2": ("rajpurkar__squad_v2/squad_v2", ("validation",), "en"),
    "korquad_v1": ("KorQuAD__squad_kor_v1/squad_kor_v1", ("validation",), "ko"),
}
LABELS = {"SUPPORTS": "TRUE", "REFUTES": "FALSE", "NOT ENOUGH INFO": "UNKNOWN"}
# Verified in each local dataset README's ClassLabel names (including xnli config).
NLI_LABELS = {0: "TRUE", 1: "UNKNOWN", 2: "FALSE"}


def public_id(value):
    """IDs are opaque identifiers, never filesystem paths or source text."""
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise ValueError("ID must be a string or integer")
    value = str(value)
    if (not value or any(c in value for c in ("/", "\\", "\0", "\n", "\r"))
            or value.startswith("~") or (len(value) > 1 and value[1] == ":")):
        raise ValueError("ID must not contain a filesystem path")
    return value


def dataset_files(data_root, dataset, split):
    datasets = {**DATASETS, **QA_DATASETS}
    if dataset not in datasets or split not in datasets[dataset][1]:
        raise ValueError("Unsupported dataset/split")
    folder = Path(data_root) / datasets[dataset][0]
    if dataset in QA_DATASETS and (folder / (split + ".json")).is_file():
        return [folder / (split + ".json")]
    files = ([folder / (split + ".jsonl")] if dataset in {"fever", "vitaminc"}
             else sorted(folder.glob(split + "-*.parquet")))
    if not files or any(not file.is_file() for file in files):
        raise FileNotFoundError("Missing local dataset files for " + dataset + "/" + split)
    return files


def source_checksums(data_root, dataset, split):
    root = Path(data_root)
    result = []
    for file in dataset_files(root, dataset, split):
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result.append({"file": file.relative_to(root).as_posix(), "sha256": digest.hexdigest()})
    return result


def read_jsonl(file):
    with Path(file).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_parquet(file):
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("Reading local parquet requires pyarrow; no download is attempted") from exc
    with parquet.ParquetFile(file) as table:
        for batch in table.iter_batches(batch_size=1024):
            yield from batch.to_pylist()


def _sentences(values):
    result = []
    for text in values:
        if text is None:
            continue
        if not isinstance(text, str):
            raise ValueError("Evidence sentence must be text or null")
        # Blank sentences mean no evidence; retain the item itself, including its label.
        if text.strip():
            result.append(text)
    return result


def adapt_record(dataset, record, *, file_name="shard.parquet", row_index=0, split=None):
    if dataset not in DATASETS and dataset not in QA_DATASETS:
        raise ValueError("Unsupported dataset")
    if dataset == "halueval_qa_full":
        # Deliberately never read the prewritten hallucinated answer.
        row = {key: record[key] for key in ("question", "knowledge", "right_answer")}
        if any(not isinstance(value, str) for value in row.values()):
            raise ValueError("QA question/knowledge/right_answer must be text")
        return {"id": public_id(f"{file_name}:{row_index}"), **row}
    if dataset in QA_DATASETS:
        split = QA_DATASETS[dataset][1][0] if split is None else split
        if split not in QA_DATASETS[dataset][1]:
            raise ValueError("Unsupported dataset/split")
        identifier = public_id(record["id"])
        context, question = record["context"], record["question"]
        answers = record["answers"]["text"]
        if (not isinstance(context, str) or not isinstance(question, str)
                or not isinstance(answers, list) or any(not isinstance(a, str) for a in answers)):
            raise ValueError("QA context/question/answers must be text")
        right_answers = list(dict.fromkeys(a for a in answers if a.strip()))
        if not right_answers:
            return None  # SQuAD v2 unanswerable questions are outside this experiment.
        return {"id": public_id(f"{dataset}:{split}:{identifier}"), "knowledge": context,
                "question": question, "right_answer": right_answers[0], "right_answers": right_answers}
    if dataset in {"fever", "vitaminc"}:
        identifier = record["id" if dataset == "fever" else "unique_id"]
        label = record["label"]
        if label not in LABELS:
            raise ValueError("Unrecognized fact-verification label")
        expect, claim = LABELS[label], record["claim"]
        evidence = record["evidence"]
        if dataset == "fever":
            if evidence is None:
                evidence = []
            if not isinstance(evidence, list) or any(
                    not isinstance(item, (list, tuple)) or len(item) < 3 for item in evidence):
                raise ValueError("FEVER evidence must contain sentence triples")
            values = [item[2] for item in evidence]
        else:
            values = [evidence]
    else:
        label = record["label"]
        if type(label) is not int or label not in NLI_LABELS:
            raise ValueError("Unrecognized integer NLI label")
        expect, claim = NLI_LABELS[label], record["hypothesis"]
        values = [record["premise"]]
        identifier = (record["guid"] if dataset == "klue_nli"
                      else f"{file_name}:{row_index}")
    if not isinstance(claim, str):
        raise ValueError("Claim must be text")
    return {"id": public_id(identifier), "lang": DATASETS[dataset][2], "claim": claim,
            "evidence": _sentences(values), "expect": expect}


def iter_rows(data_root, dataset, split):
    seen = set()
    for file in dataset_files(data_root, dataset, split):
        reader = read_jsonl if dataset in {"fever", "vitaminc"} else read_parquet
        records = (json.loads(file.read_text(encoding="utf-8")) if file.suffix == ".json"
                   else reader(file))
        for index, record in enumerate(records):
            row = adapt_record(dataset, record, file_name=file.name, row_index=index, split=split)
            if row is None:
                continue
            if row["id"] in seen:
                raise ValueError("Duplicate dataset ID")
            seen.add(row["id"])
            yield row


def load_rows(data_root, dataset, split, ids=None):
    """Filter by ID and retain sample order, so --limit selects the same prefix."""
    if ids is None:
        return list(iter_rows(data_root, dataset, split))
    ids = [public_id(value) for value in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample ID")
    wanted = set(ids)
    found = {row["id"]: row for row in iter_rows(data_root, dataset, split)
             if row["id"] in wanted}
    if set(found) != wanted:
        raise ValueError("Sample contains IDs absent from this dataset/split")
    return [found[identifier] for identifier in ids]

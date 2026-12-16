"""Local RAG output adapters. Raw text is held in memory, never in result records."""
import json
from pathlib import Path

from hallucination_cure import LanguageManager
from eval.external.adapters import public_id, read_parquet

RAG_DATASETS = {
    "ragtruth": ("wandb__RAGTruth-processed/data", ("train", "test")),
    "halueval_qa": ("pminervini__HaluEval/qa_samples", ("data",)),
    "halueval_dialogue": ("pminervini__HaluEval/dialogue_samples", ("data",)),
    "halueval_summarization": ("pminervini__HaluEval/summarization_samples", ("data",)),
}


def dataset_files(data_root, dataset, split):
    if dataset not in RAG_DATASETS or split not in RAG_DATASETS[dataset][1]:
        raise ValueError("Unsupported RAG dataset/split (HaluEval samples use --split data)")
    folder = Path(data_root) / RAG_DATASETS[dataset][0]
    # Explicit tiny JSON fixture path; never masquerade JSON as Parquet.
    fixture = folder / (split + ".json")
    files = [fixture] if fixture.is_file() else sorted(folder.glob(split + "-*.parquet"))
    if not files:
        raise FileNotFoundError("Missing local RAG dataset files")
    return files


def adapt_record(dataset, record, *, file_name="fixture.json", row_index=0, languages=None):
    languages = languages or LanguageManager()
    if dataset == "ragtruth":
        answer, context = record["output"], record["context"]
        spans = record["hallucination_labels"]
        spans = json.loads(spans) if isinstance(spans, str) else spans
        if not isinstance(spans, list):
            raise ValueError("RAGTruth hallucination_labels must be a JSON array")
        for span in spans:
            if (not isinstance(span, dict) or type(span.get("start")) is not int
                    or type(span.get("end")) is not int
                    or not 0 <= span["start"] < span["end"] <= len(answer)):
                raise ValueError("Invalid RAGTruth hallucination span")
        label = bool(spans)
        identifier, task = record["id"], record["task_type"]
    elif dataset in RAG_DATASETS:
        kind = dataset.removeprefix("halueval_")
        answer = record[{"qa": "answer", "dialogue": "response", "summarization": "summary"}[kind]]
        context = record["document" if kind == "summarization" else "knowledge"]
        if record["hallucination"] not in {"yes", "no"}:
            raise ValueError("HaluEval hallucination must be yes/no")
        label, spans = record["hallucination"] == "yes", None
        identifier, task = f"{file_name}:{row_index}", kind
    else:
        raise ValueError("Unsupported RAG dataset")
    if not isinstance(answer, str) or not isinstance(context, str) or not isinstance(task, str):
        raise ValueError("RAG answer/context/task must be text")
    sentences = []
    for claim in languages.split_claims(answer):
        start, end = claim.span
        sentences.append({"text": claim.text, "start": start, "end": end,
                          "hallucinated": None if spans is None else any(
                              start < span["end"] and end > span["start"] for span in spans)})
    paragraphs = [p.strip() for p in context.splitlines() if p.strip()]
    return {"id": public_id(identifier), "task": task, "context": paragraphs, "answer": answer,
            "sentences": sentences, "answer_hallucinated": label}


def iter_rows(data_root, dataset, split):
    languages, seen = LanguageManager(), set()
    for file in dataset_files(data_root, dataset, split):
        records = (json.loads(file.read_text(encoding="utf-8")) if file.suffix == ".json"
                   else read_parquet(file))
        for index, record in enumerate(records):
            row = adapt_record(dataset, record, file_name=file.name, row_index=index, languages=languages)
            if row["id"] in seen:
                raise ValueError("Duplicate dataset ID")
            seen.add(row["id"])
            yield row


def load_rows(data_root, dataset, split, ids=None):
    if ids is None:
        return list(iter_rows(data_root, dataset, split))
    ids = [public_id(i) for i in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample ID")
    wanted = set(ids)
    found = {r["id"]: r for r in iter_rows(data_root, dataset, split) if r["id"] in wanted}
    if set(found) != wanted:
        raise ValueError("Sample contains IDs absent from this dataset/split")
    return [found[i] for i in ids]

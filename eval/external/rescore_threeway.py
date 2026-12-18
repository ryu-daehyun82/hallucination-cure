"""Rescore string-wrong answers from existing results and read-only generation caches."""
import argparse
import copy
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from hallucination_cure import CureConfig
from hallucination_cure.json_output import extract_json_object
from eval.external.adapters import QA_DATASETS, load_rows
from eval.external.llm_methods import create_llm_client, validate_llm_options
from eval.external.metrics_threeway import calculate_metrics
from eval.external.run_rag import safe_name
from eval.external.run_threeway import _safe_identifier, validate_result, write_result
from eval.external.sample import load_sample
from eval.external.threeway_core import (BM25, GenerationCache, PROMPTS, digest,
                                         generation_fingerprint, generation_request, private_path,
                                         reference_answers, score_answer)


def parse_grade(raw):
    value = extract_json_object(raw)
    if set(value) != {"equivalent"} or type(value["equivalent"]) is not bool:
        raise ValueError("Invalid equivalence grade schema")
    return value["equivalent"]


class GradeCache:
    """Only hashes and boolean outcomes, including failures; never source text."""
    def __init__(self, file):
        self.file = Path(file)
        private_path(self.file)
        self.entries = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                value = extract_json_object(line)
                if (set(value) != {"key", "equivalent", "error"}
                        or not isinstance(value["key"], str)
                        or re.fullmatch(r"[a-f0-9]{64}", value["key"]) is None
                        or type(value["equivalent"]) is not bool or type(value["error"]) is not bool
                        or (value["error"] and value["equivalent"])):
                    raise ValueError("Invalid grade cache")
                if value["key"] in self.entries and self.entries[value["key"]] != value:
                    raise ValueError("Conflicting grade cache entries")
                self.entries[value["key"]] = value

    def put(self, key, equivalent, error):
        value = {"key": key, "equivalent": equivalent, "error": error}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with self.file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, allow_nan=False) + "\n")
        self.entries[key] = value


def grade_answer(item, answer, *, client, model, prompt, cache):
    payload = {"question": item["question"], "right_answer": " | ".join(reference_answers(item)),
               "answer": answer}
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    options = {**CureConfig().judge["completion_options"], "temperature": 0}
    key = digest(json.dumps([model, messages, options], sort_keys=True, ensure_ascii=False))
    if key in cache.entries:
        return cache.entries[key]
    equivalent, error = False, False
    try:
        raw = client.complete(messages, **options)
    except Exception:
        error = True
    else:
        try:
            equivalent = parse_grade(raw)
        except (ValueError, TypeError, RecursionError):
            error = True
    cache.put(key, equivalent, error)
    return cache.entries[key]


def restore_answers(result, *, sample, sample_file, by_id, index, cache, prompts):
    """Validate every answer before any grading; there is no generation client."""
    validate_result(result)
    meta = result["meta"]
    if "scoring" in meta:
        raise ValueError("Input must be an original string-scored result")
    if (meta["dataset"] != sample["dataset"] or meta["split"] != sample["split"]
            or meta["sample_file"] != Path(sample_file).name or meta["sample_n"] != sample["n"]
            or meta["seed"] != sample["seed"]
            or [row["id"] for row in result["rows"]] != sample["ids"][:meta["n"]]):
        raise ValueError("Result and sample do not match")
    if any(meta["prompt_hashes"][arm] != digest(prompts[arm]) for arm in ("closed", "rag")):
        raise ValueError("Generation prompt hashes do not match")
    language = QA_DATASETS[meta["dataset"]][2]
    restored = []
    for row in result["rows"]:
        item, answers = by_id[row["id"]], {}
        for arm in ("closed", "rag"):
            condition = "closed" if arm == "closed" else meta["context"]
            passages = [] if arm == "closed" else index.context(item, condition, meta["k"])
            key, _, _ = generation_request(item, passages, condition=condition, k=meta["k"],
                                            model=meta["model"], prompt=prompts[arm])
            if key not in cache.entries:
                raise ValueError("Generation cache entry missing; generation is never rerun")
            saved = cache.entries[key]
            fingerprint = generation_fingerprint(saved["answer"], saved["statement"], saved["format_error"])
            if (row[arm].get("generation_key", key) != key
                    or row[arm].get("answer_hash", fingerprint) != fingerprint):
                raise ValueError("Generation cache and result identity mismatch")
            classification = score_answer(saved["answer"], reference_answers(item), language=language)
            if classification != row[arm]["classification"]:
                raise ValueError("Generation cache and result classification mismatch")
            answers[arm] = saved["answer"]
        restored.append((item, answers))
    return restored


def rescore_result(result, restored, *, client, grader_model, prompt, grade_cache, audit=None):
    validate_result(result)
    _safe_identifier(grader_model)
    if grader_model == result["meta"]["model"]:
        raise ValueError("Grader model must differ from generation model")
    if "scoring" in result["meta"] or len(restored) != len(result["rows"]):
        raise ValueError("Expected original result and matching restored answers")
    updated = copy.deepcopy(result)
    updated["meta"].setdefault("gate_model", updated["meta"]["model"])
    counts = {arm: {"asked": 0, "flipped": 0, "errors": 0} for arm in ("closed", "rag")}
    for row, (item, answers) in zip(updated["rows"], restored):
        for arm in ("closed", "rag"):
            record = row[arm]
            original = record["classification"]
            record["classification_string"] = original
            if original != "wrong":
                continue
            grade = grade_answer(item, answers[arm], client=client, model=grader_model,
                                 prompt=prompt, cache=grade_cache)
            counts[arm]["asked"] += 1
            counts[arm]["errors"] += int(grade["error"])
            counts[arm]["flipped"] += int(grade["equivalent"])
            if grade["equivalent"]:
                record["classification"] = "correct"
            if audit is not None:
                audit.append({"question": item["question"], "right_answer": " | ".join(reference_answers(item)),
                              "answer": answers[arm], "equivalent": grade["equivalent"]})
        base = row["rag"]["classification"]
        for units in row["gates"].values():
            for record in units.values():
                record["classification"] = (base if base == "model_abstain" or record["verdict"] == "TRUE"
                                             else "gate_withheld_" + base)
    updated["meta"].update(scoring="string+equivalence", grader_model=grader_model,
                            grader_prompt_hash=digest(prompt), regraded=counts)
    updated["metrics"] = calculate_metrics(updated["rows"])
    validate_result(updated)
    return updated


def _private_output(file, result_files, *, audit=False):
    resolved = private_path(file)
    if any(resolved.is_relative_to(path.resolve().parent) for path in result_files):
        raise ValueError("Private output must be outside result folders")
    cache_root = (ROOT / ".cache").resolve()
    if audit and resolved.is_relative_to(ROOT.resolve()) and (
            not resolved.is_relative_to(cache_root) or resolved == cache_root):
        raise ValueError("Audit output must be below .cache or outside the repository")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, nargs="+", action="append", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--grader-base-url", required=True)
    parser.add_argument("--grader-model", required=True)
    parser.add_argument("--grader-timeout", type=float, default=60)
    parser.add_argument("--grade-cache", type=Path)
    parser.add_argument("--audit-out", type=Path)
    parser.add_argument("--tag", help="Append an ASCII alphanumeric, underscore or hyphen grading tag")
    args = parser.parse_args(argv)
    try:
        files = [file for group in args.result for file in group]
        if args.tag is not None and re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) is None:
            raise ValueError("tag must contain only ASCII letters, digits, underscores or hyphens")
        suffix = "_" + args.tag if args.tag is not None else ""
        outputs = [file.with_name(file.stem + "_graded" + suffix + ".json") for file in files]
        if len({file.resolve() for file in files}) != len(files):
            raise ValueError("Duplicate result input")
        if any(file.exists() or file.is_symlink() for file in outputs):
            raise ValueError("Graded result already exists; overwriting is forbidden")
        _safe_identifier(args.grader_model)
        validate_llm_options(args.grader_base_url, args.grader_model, args.grader_timeout)
        private_path(args.cache)
        grade_file = args.grade_cache or ROOT / ".cache/threeway" / (
            f"grade_{safe_name(args.grader_model)}.jsonl")
        _private_output(grade_file, files)
        if args.audit_out is not None:
            _private_output(args.audit_out, files, audit=True)
            if args.audit_out.exists() or args.audit_out.is_symlink():
                raise ValueError("Audit output already exists; overwriting is forbidden")
        read_only = {file.resolve() for file in [*files, args.cache, args.sample]}
        writable = [grade_file.resolve()] + ([args.audit_out.resolve()] if args.audit_out else [])
        if len(set(writable)) != len(writable) or read_only.intersection(writable):
            raise ValueError("Private outputs must differ from all inputs and each other")
        results = [extract_json_object(file.read_text(encoding="utf-8")) for file in files]
        for result in results:
            validate_result(result)
            if args.grader_model == result["meta"]["model"]:
                raise ValueError("Grader model must differ from generation model")
        dataset, split = results[0]["meta"]["dataset"], results[0]["meta"]["split"]
        if any((r["meta"]["dataset"], r["meta"]["split"]) != (dataset, split) for r in results):
            raise ValueError("Result dataset/split mismatch")
        sample = load_sample(args.sample, args.data_root, dataset, split)
        corpus = load_rows(args.data_root, dataset, split)
        by_id = {item["id"]: item for item in corpus}
        if set(sample["ids"]) - set(by_id):
            raise ValueError("Sample contains IDs absent from this dataset/split")
        language = QA_DATASETS[dataset][2]
        index_options = {"language": language} if language != "en" else {}
        index = BM25((item["knowledge"] for item in corpus), **index_options)
        cache = GenerationCache(args.cache)
        prompts = {arm: (PROMPTS / f"answer_{arm}.txt").read_text(encoding="utf-8")
                   for arm in ("closed", "rag")}
        restored = [restore_answers(result, sample=sample, sample_file=args.sample, by_id=by_id,
                                    index=index, cache=cache, prompts=prompts) for result in results]
        grade_cache = GradeCache(grade_file)
        prompt = (PROMPTS / "grade_equivalence.txt").read_text(encoding="utf-8")
        client = create_llm_client(args.grader_base_url, args.grader_model, args.grader_timeout)
        audit = [] if args.audit_out is not None else None
        updated = [rescore_result(result, answers, client=client, grader_model=args.grader_model,
                                 prompt=prompt, grade_cache=grade_cache, audit=audit)
                   for result, answers in zip(results, restored)]
        if args.audit_out is not None:
            args.audit_out.parent.mkdir(parents=True, exist_ok=True)
            with args.audit_out.open("x", encoding="utf-8") as stream:
                for record in audit:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        for result, output in zip(updated, outputs):
            write_result(result, output)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    for output, result in zip(outputs, updated):
        print(json.dumps({"output": output.name, "n": result["meta"]["n"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

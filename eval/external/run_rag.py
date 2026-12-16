"""Evaluate local RAG outputs; do not serialize source text or absolute paths."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from hallucination_cure import (Claim, ConsensusVerifier, Evidence, LanguageManager, LLMRelationJudge,
                                NLIJudge, Verdict)
from eval.baselines.retrieval import jaccard_similarity
from eval.external.adapters import public_id
from eval.external.llm_methods import (CountedClient, create_llm_client, load_raw_prompt, raw_judge,
                                       validate_llm_options)
from eval.external.metrics_rag import calculate_metrics
from eval.external.rag_adapters import RAG_DATASETS, load_rows
from eval.external.sample import load_sample

SAFE_CODES = {"not_a_claim", "no_evidence", "judge_request_error", "judge_format_error",
              "candidate_bound_judgment", "judges_disagree", "judge_abstained", "consensus_agreed",
              "refuted_false_evidence_is_not_proof", "model_error", "format_error", "timeout",
              "request_error"}


def select_context(context, claim, max_sentences, languages):
    if type(max_sentences) is not int or max_sentences < 1:
        raise ValueError("max-context-sentences must be positive")
    sentences = [c.text for paragraph in context for c in languages.split_claims(paragraph)]
    if len(sentences) > max_sentences:
        # Include zero-score ties as well, retaining exactly the configured cap.
        sentences = [text for _, text in sorted(enumerate(sentences), key=lambda pair: (
            -jaccard_similarity(claim.text, pair[1]), pair[0]))[:max_sentences]]
    return [Evidence(f"context:{i}", text, "rag_context") for i, text in enumerate(sentences)]


def merge_flags(sentences):
    return any(s["flagged"] for s in sentences)


def evaluate_rows(dataset, *, method, judge=None, llm_client=None, max_context_sentences=200):
    if method not in {"llm-raw", "nli", "consensus"}:
        raise ValueError("Unknown RAG method")
    if type(max_context_sentences) is not int or max_context_sentences < 1:
        raise ValueError("max-context-sentences must be positive")
    if judge is None and (method != "llm-raw" or llm_client is None):
        raise ValueError("A configured judge or raw LLM client is required")
    languages, rows = LanguageManager(), []
    prompt = load_raw_prompt() if method == "llm-raw" and judge is None else None
    total_calls = errors = 0
    for number, item in enumerate(dataset, 1):
        sentences = []
        for index, sentence in enumerate(item["sentences"]):
            start = perf_counter()
            lang = languages.detect(sentence["text"])
            pack = languages.get(lang)
            claim = Claim(sentence["text"], lang)
            assertive = pack is not None and pack.analyze(claim.text).modality == "assert"
            verdict, codes, calls, error = Verdict.UNKNOWN, [], 0, False
            if not assertive:
                codes = ["not_a_claim"]
            else:
                evidence = select_context(item["context"], claim, max_context_sentences, languages)
                before = getattr(judge, "model_calls", 0)
                try:
                    if method == "llm-raw" and judge is None:
                        counted = CountedClient(llm_client)
                        value, diagnostics = raw_judge({"claim": claim.text,
                                                       "evidence": [e.text for e in evidence]}, counted, prompt)
                        verdict, calls = Verdict(value), diagnostics["model_calls"]
                        error = diagnostics["model_error"]
                        codes = list(diagnostics["model_error_counts"])
                    elif isinstance(judge, ConsensusVerifier):
                        result = judge.judge_evidences(claim, evidence)
                        verdict, codes = result.verdict, result.reasons
                        calls = judge.model_calls - before
                    else:
                        verdict, _, meta = judge.judge(claim, evidence)
                        codes, calls = meta.get("reason_codes", []), meta.get("model_calls", 0)
                    if not isinstance(verdict, Verdict):
                        raise ValueError("Invalid judge verdict")
                    error = error or any(c in {"judge_request_error", "judge_format_error"} for c in codes)
                    if error:
                        verdict = Verdict.UNKNOWN
                except Exception:
                    verdict, codes, error = Verdict.UNKNOWN, ["model_error"], True
                    calls = max(0, getattr(judge, "model_calls", 0) - before)
            safe = [code for code in codes if code in SAFE_CODES or re.fullmatch(
                r"judge:[A-Za-z0-9_-]+=(TRUE|FALSE|UNKNOWN)", code)]
            sentences.append({"index": index, "verdict": verdict.value,
                              "reason_codes": safe, "hallucinated": sentence["hallucinated"],
                              "assertive": assertive, "flagged": assertive and verdict is not Verdict.TRUE,
                              "model_calls": calls, "model_error": error,
                              "elapsed_seconds": perf_counter() - start})
            total_calls += calls
            errors += int(error)
        rows.append({"id": public_id(item["id"]), "answer_hallucinated": item["answer_hallucinated"],
                     "flagged": merge_flags(sentences), "sentences": sentences})
        if number % 100 == 0:
            print(f"processed={number} method={method} model_calls={total_calls} model_errors={errors}",
                  file=sys.stderr, flush=True)
    return rows


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-") or "model"


def build_result(rows, *, method, model, dataset, split, sample, max_context_sentences=200,
                 nli_threshold=.5, nli_model=None, setup_seconds=0.0, data_load_seconds=0.0):
    errors = Counter(code for row in rows for s in row["sentences"] if s["model_error"]
                     for code in s["reason_codes"] if code in {
                         "model_error", "judge_request_error", "judge_format_error", "timeout",
                         "format_error", "request_error"})
    return {"meta": {"method": method, "model": model, "dataset": dataset, "split": split,
                     "n": len(rows), "sample_n": sample["n"], "sample_seed": sample["seed"],
                     "limited": len(rows) < sample["n"], "source_files": sample["source_files"],
                     "max_context_sentences": max_context_sentences,
                     "nli_threshold": nli_threshold if method != "llm-raw" else None,
                     "nli_model": nli_model, "setup_seconds": setup_seconds,
                     "data_load_seconds": data_load_seconds,
                     "model_calls": sum(s["model_calls"] for r in rows for s in r["sentences"]),
                     "model_error_sentences": sum(s["model_error"] for r in rows for s in r["sentences"]),
                     "model_error_counts": dict(errors)},
            "metrics": calculate_metrics(rows), "rows": rows}


def validate_result(result):
    if set(result) != {"meta", "metrics", "rows"}:
        raise ValueError("Unexpected result fields")
    allowed_meta = {"method", "model", "dataset", "split", "n", "sample_n", "sample_seed", "limited",
                    "source_files", "max_context_sentences", "nli_threshold", "nli_model", "setup_seconds",
                    "data_load_seconds", "model_calls", "model_error_sentences", "model_error_counts"}
    if set(result["meta"]) - allowed_meta:
        raise ValueError("Unexpected result metadata")
    for row in result["rows"]:
        if set(row) != {"id", "answer_hallucinated", "flagged", "sentences"}:
            raise ValueError("Unexpected result row fields")
        public_id(row["id"])
        for sentence in row["sentences"]:
            if set(sentence) != {"index", "verdict", "reason_codes", "hallucinated", "assertive", "flagged",
                                  "model_calls", "model_error", "elapsed_seconds"}:
                raise ValueError("Unexpected sentence fields")
            if sentence["verdict"] not in {"TRUE", "FALSE", "UNKNOWN"}:
                raise ValueError("Unexpected verdict")
            if any(c not in SAFE_CODES and not re.fullmatch(r"judge:[A-Za-z0-9_-]+=(TRUE|FALSE|UNKNOWN)", c)
                   for c in sentence["reason_codes"]):
                raise ValueError("Unexpected reason code")
    def check(value):
        if isinstance(value, dict):
            if set(value) & {"text", "claim", "context", "answer", "question", "query", "document", "output",
                             "evidence", "raw", "path", "base_url", "api_key"}:
                raise ValueError("Source text must not be serialized")
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
        elif isinstance(value, str):
            if ("://" in value or value.startswith(("/", "\\", "~")) or "/Users/" in value
                    or "/home/" in value or re.match(r"^[A-Za-z]:[/\\]", value)):
                raise ValueError("URLs/absolute paths must not be serialized")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Nonfinite result")
    check(result["meta"])
    check(result["rows"])
    metric_keys = {"answer", "sentence", "hallucination_reduction", "normal_sentence_removal_rate",
                   "seconds_per_sentence", "model_calls_per_sentence", "ci95", "bootstrap", "unit",
                   "random_baseline", "repeats", "seed", "n", "hallucinated", "flagged", "recall",
                   "precision", "f1", "false_alarm_rate", "flagged_sentences", "eligible_sentences",
                   "answer_recall", "sentence_recall", "mean", "simulation_interval_95"}
    def check_metrics(value):
        if isinstance(value, dict):
            if set(value) - metric_keys:
                raise ValueError("Unexpected metric fields")
            for key, child in value.items():
                if key == "unit" and child == "answer":
                    continue
                check_metrics(child)
        elif isinstance(value, list):
            for child in value:
                check_metrics(child)
        elif value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError("Metrics must contain only finite numeric values")
    check_metrics(result["metrics"])


def write_result(result, output):
    validate_result(result)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("llm-raw", "nli", "consensus"))
    parser.add_argument("--dataset", required=True, choices=RAG_DATASETS)
    parser.add_argument("--split", required=True)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--llm-base-url")
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-timeout", type=float, default=60)
    parser.add_argument("--nli-model-path", type=Path)
    parser.add_argument("--nli-threshold", type=float, default=.5)
    parser.add_argument("--max-context-sentences", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if (args.limit is not None and args.limit < 1) or args.max_context_sentences < 1:
            raise ValueError("limit and max-context-sentences must be positive")
        if not 0 <= args.nli_threshold <= 1:
            raise ValueError("nli-threshold must be finite and between 0 and 1")
        if args.method != "nli":
            validate_llm_options(args.llm_base_url, args.llm_model, args.llm_timeout)
        if args.method != "llm-raw" and (args.nli_model_path is None or not args.nli_model_path.is_dir()):
            raise ValueError("Set --nli-model-path to an existing local NLI directory; no download is attempted")
        start = perf_counter()
        sample = load_sample(args.sample, args.data_root, args.dataset, args.split)
        dataset = load_rows(args.data_root, args.dataset, args.split, sample["ids"])
        dataset = dataset[:args.limit] if args.limit else dataset
        data_seconds = perf_counter() - start
        start = perf_counter()
        client = (create_llm_client(args.llm_base_url, args.llm_model, args.llm_timeout)
                  if args.method != "nli" else None)
        nli = NLIJudge(args.nli_model_path, args.nli_threshold) if args.method != "llm-raw" else None
        judge = (ConsensusVerifier([LLMRelationJudge(client), nli]) if args.method == "consensus" else nli)
        setup_seconds = perf_counter() - start
        rows = evaluate_rows(dataset, method=args.method, judge=judge, llm_client=client,
                             max_context_sentences=args.max_context_sentences)
        model = args.nli_model_path.name if args.method == "nli" else args.llm_model
        result = build_result(rows, method=args.method, model=model, dataset=args.dataset, split=args.split,
                              sample=sample, nli_threshold=args.nli_threshold,
                              max_context_sentences=args.max_context_sentences,
                              nli_model=args.nli_model_path.name if args.nli_model_path else None,
                              setup_seconds=setup_seconds, data_load_seconds=data_seconds)
        output = args.output or ROOT / "eval/results/rag" / (
            f"{args.method}_{safe_name(model)}_{args.dataset}_{args.split}.json")
        write_result(result, output)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": output.name, "n": len(rows), "answer": result["metrics"]["answer"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

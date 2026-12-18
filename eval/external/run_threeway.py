"""Compare delivered closed/RAG answers and gates over the exact same RAG answers."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from hallucination_cure import (ConsensusVerifier, LLMRelationJudge, NLIJudge, QuestionConditionJudge,
                                QuestionDerivationJudge, StructuralVerifier,
                                __version__ as cure_version)
from hallucination_cure.config import data_resource
from eval.external.adapters import QA_DATASETS, load_rows, public_id
from eval.external.llm_methods import create_llm_client, load_raw_prompt, validate_llm_options
from eval.external.metrics_threeway import CLASSES, calculate_metrics
from eval.external.run_rag import safe_name
from eval.external.sample import load_sample
from eval.external.threeway_core import (BM25, CONTEXTS, DERIVATION_DEFAULTS, GATES, UNITS,
                                         GateCacheClient, GenerationCache, PROMPTS,
                                         MiniCheckGate, RawGate, digest, evaluate_rows, gate_units,
                                         private_path, require_cached_generation, safe_codes)

DATASET, SPLIT = "halueval_qa_full", "data"
GEN_FIELDS = {"classification", "model_calls", "elapsed_seconds", "cache_hit", "format_error", "model_error"}
GRADED_GEN_FIELDS = GEN_FIELDS | {"classification_string"}
GRADE_META_FIELDS = {"scoring", "grader_model", "grader_prompt_hash", "regraded"}
GATE_FIELDS = {"classification", "verdict", "reason_codes", "model_calls", "model_error", "format_error",
               "elapsed_seconds", "skipped"}
SUMMARY_FIELDS = set(CLASSES) | {"n", "delivered", "format_error", "wrong_rate_all", "wrong_rate_delivered",
    "answer_rate", "wrong_reduction", "correct_retention", "gate_precision", "gate_recall", "model_errors",
    "generation_model_calls_per_question", "gate_model_calls_per_question", "generation_seconds_per_question",
    "gate_seconds_per_question", "model_calls_per_question", "cache_hits", "ci95"}
CI_FIELDS = {"wrong_rate_all", "wrong_reduction", "correct_retention"}
RANDOM_FIELDS = {"repeats", "seed", "delivered_b", "withheld", "expected_remaining_wrong",
                 "simulation_interval_95", "actual_remaining_wrong", "better_than_random"}


def prompt_hashes(gates=()):
    hashes = {**{name: digest((PROMPTS / f"answer_{name}.txt").read_text(encoding="utf-8"))
               for name in ("closed", "rag")}, "llm-raw": digest(load_raw_prompt()),
            "relation": digest(data_resource("prompts/judge_relation.txt").read_text(encoding="utf-8"))}
    if "condition" in gates:
        hashes["condition"] = digest(data_resource("prompts/condition_check.txt").read_text(encoding="utf-8"))
    if "derivation" in gates:
        for name in ("derivation", "answer_equivalence"):
            hashes[name] = digest(data_resource(f"prompts/{name}.txt").read_text(encoding="utf-8"))
    return hashes


def build_result(rows, *, model, context, k, sample, sample_file, gates, evidence_units,
                 nli_model=None, nli_threshold=.5, gate_model=None, gate_cache_hits=0,
                 derivation_require_quotes=True, derivation_structured_output=False,
                 minicheck_model=None, minicheck_threshold=.5):
    dataset = sample.get("dataset", DATASET)
    split = sample.get("split", QA_DATASETS[dataset][1][0])
    # Keep legacy HaluEval metadata byte-compatible, including its lack of language.
    language_meta = {"language": QA_DATASETS[dataset][2]} if dataset != DATASET else {}
    minicheck_meta = ({"minicheck_model": minicheck_model, "minicheck_threshold": minicheck_threshold}
                      if "minicheck" in gates else {})
    return {"meta": {"schema_version": 1, "dataset": dataset, "split": split, **language_meta,
                     **minicheck_meta,
                     "sample_file": Path(sample_file).name, "sample_n": sample["n"],
                     "n": len(rows), "seed": sample["seed"], "k": k, "context": context,
                     "model": model, "gate_model": model if gate_model is None else gate_model,
                     "gate_cache_hits": gate_cache_hits,
                     "derivation_require_quotes": derivation_require_quotes,
                     "derivation_structured_output": derivation_structured_output,
                     "nli_model": nli_model, "nli_threshold": nli_threshold,
                     "prompt_hashes": prompt_hashes(gates), "tool_version": cure_version,
                     "gates": list(gates), "evidence_units": list(evidence_units)},
            "metrics": calculate_metrics(rows), "rows": rows}


def _finite_tree(value):
    if isinstance(value, dict):
        for child in value.values():
            _finite_tree(child)
    elif isinstance(value, list):
        for child in value:
            _finite_tree(child)
    elif value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
        raise ValueError("Metrics must contain only finite numeric values")


def _safe_identifier(value):
    if (not isinstance(value, str) or not value.strip() or "://" in value
            or value.startswith(("/", "\\", "~")) or re.search(r"[A-Za-z]:[/\\]", value)
            or re.search(r"/(?:Users|home)/", value) or any(ord(c) < 32 for c in value)):
        raise ValueError("Invalid public identifier")


def _diagnostics(record, fields):
    identity = {"generation_key", "answer_hash"} if "cache_hit" in fields else set()
    if (set(record) - identity != fields or record["classification"] not in CLASSES
            or (identity.intersection(record) and not identity <= set(record))):
        raise ValueError("Unexpected outcome fields/classification")
    for key in identity.intersection(record):
        if not isinstance(record[key], str) or re.fullmatch(r"[a-f0-9]{64}", record[key]) is None:
            raise ValueError("Invalid generation identity hash")
    if type(record["model_calls"]) is not int or record["model_calls"] < 0:
        raise ValueError("Invalid call count")
    elapsed = record["elapsed_seconds"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid elapsed time")
    for field in ("model_error", "format_error", "cache_hit" if "cache_hit" in fields else "skipped"):
        if type(record[field]) is not bool:
            raise ValueError("Invalid diagnostic flag")
    if record["format_error"] and not record["model_error"]:
        raise ValueError("Format errors must remain model errors")


def validate_result(result):
    """Exact nested allowlists: no source strings or arbitrary diagnostic payloads."""
    if set(result) != {"meta", "metrics", "rows"}:
        raise ValueError("Unexpected result fields")
    meta = result["meta"]
    graded = "scoring" in meta
    meta_fields = {"schema_version", "dataset", "split", "sample_file", "sample_n", "n", "seed", "k",
                   "context", "model", "nli_model", "nli_threshold", "prompt_hashes", "tool_version",
                   "gates", "evidence_units"} | (GRADE_META_FIELDS if graded else set())
    if not meta_fields <= set(meta) <= meta_fields | {
            "gate_model", "gate_cache_hits", "derivation_require_quotes", "derivation_structured_output",
            "language", "minicheck_model", "minicheck_threshold"}:
        raise ValueError("Unexpected result metadata")
    minicheck_fields = {"minicheck_model", "minicheck_threshold"}
    if "minicheck" in meta["gates"]:
        if not minicheck_fields <= set(meta) or QA_DATASETS[meta["dataset"]][2] != "en":
            raise ValueError("MiniCheck requires English data and model metadata")
        _safe_identifier(meta["minicheck_model"])
        public_id(meta["minicheck_model"])
        if type(meta["minicheck_threshold"]) not in (int, float) or not 0 <= meta["minicheck_threshold"] <= 1:
            raise ValueError("Invalid MiniCheck threshold")
    elif minicheck_fields.intersection(meta):
        raise ValueError("Unexpected MiniCheck metadata")
    if type(meta.get("gate_cache_hits", 0)) is not int or meta.get("gate_cache_hits", 0) < 0:
        raise ValueError("Invalid gate cache hit count")
    if type(meta.get("derivation_require_quotes", True)) is not bool:
        raise ValueError("Invalid derivation quote requirement")
    if type(meta.get("derivation_structured_output", False)) is not bool:
        raise ValueError("Invalid derivation structured output flag")
    if graded:
        _safe_identifier(meta["grader_model"])
        if (meta["scoring"] != "string+equivalence" or meta["grader_model"] == meta["model"]
                or not isinstance(meta["grader_prompt_hash"], str)
                or re.fullmatch(r"[a-f0-9]{64}", meta["grader_prompt_hash"]) is None):
            raise ValueError("Invalid equivalence grader configuration")
        if not isinstance(meta["regraded"], dict) or set(meta["regraded"]) != {"closed", "rag"}:
            raise ValueError("Invalid regraded counts")
        for counts in meta["regraded"].values():
            if (not isinstance(counts, dict) or set(counts) != {"asked", "flipped", "errors"}
                    or any(type(v) is not int or v < 0 for v in counts.values())
                    or counts["flipped"] + counts["errors"] > counts["asked"]):
                raise ValueError("Invalid regraded counts")
    if (meta["schema_version"] != 1 or meta["dataset"] not in QA_DATASETS
            or meta["split"] not in QA_DATASETS[meta["dataset"]][1]
            or meta["context"] not in CONTEXTS):
        raise ValueError("Invalid result configuration")
    expected_language = QA_DATASETS[meta["dataset"]][2]
    if (("language" in meta and meta["language"] != expected_language)
            or (meta["dataset"] != DATASET and "language" not in meta)):
        raise ValueError("Invalid result language")
    for key in ("sample_n", "n", "k"):
        if type(meta[key]) is not int or meta[key] < 1:
            raise ValueError("Invalid result count")
    if (type(meta["seed"]) is not int or meta["n"] != len(result["rows"])
            or meta["n"] > meta["sample_n"]):
        raise ValueError("Invalid sample count/seed")
    for key in ("model", "sample_file", "tool_version"):
        _safe_identifier(meta[key])
    _safe_identifier(meta.get("gate_model", meta["model"]))
    public_id(meta["sample_file"])
    if re.fullmatch(r"[0-9]+(?:\.[0-9A-Za-z_-]+)+", meta["tool_version"]) is None:
        raise ValueError("Invalid tool version")
    if meta["nli_model"] is not None:
        public_id(meta["nli_model"])
        _safe_identifier(meta["nli_model"])
    if type(meta["nli_threshold"]) not in (int, float) or not 0 <= meta["nli_threshold"] <= 1:
        raise ValueError("Invalid NLI threshold")
    for key, allowed in (("gates", GATES), ("evidence_units", UNITS)):
        if (not isinstance(meta[key], list) or not meta[key] or len(set(meta[key])) != len(meta[key])
                or set(meta[key]) - set(allowed)):
            raise ValueError("Invalid gate/unit configuration")
    expected_hashes = {"closed", "rag", "llm-raw", "relation"}
    if "condition" in meta["gates"]:
        expected_hashes.add("condition")
    if "derivation" in meta["gates"]:
        expected_hashes.update(("derivation", "answer_equivalence"))
    if (set(meta["prompt_hashes"]) != expected_hashes
            or any(not isinstance(h, str) or re.fullmatch(r"[a-f0-9]{64}", h) is None
                   for h in meta["prompt_hashes"].values())):
        raise ValueError("Invalid prompt hashes")
    ids = set()
    for row in result["rows"]:
        if set(row) != {"id", "context", "closed", "rag", "gates", "retrieval_hit"}:
            raise ValueError("Unexpected result row fields")
        identifier = public_id(row["id"])
        if identifier in ids or row["context"] != meta["context"]:
            raise ValueError("Duplicate ID or context mismatch")
        ids.add(identifier)
        if ((meta["context"] == "retrieved" and type(row["retrieval_hit"]) is not bool)
                or (meta["context"] != "retrieved" and row["retrieval_hit"] is not None)):
            raise ValueError("Invalid retrieval hit")
        for arm in ("closed", "rag"):
            record = row[arm]
            _diagnostics(record, GRADED_GEN_FIELDS if graded else GEN_FIELDS)
            if graded:
                original, current = record["classification_string"], record["classification"]
                if (original not in CLASSES[:3] or (original != current and
                        (original != "wrong" or current != "correct"))):
                    raise ValueError("Only string-wrong answers can become correct")
            if record["classification"] not in CLASSES[:3] or (record["model_error"] and
                    record["classification"] != "model_abstain"):
                raise ValueError("Invalid generation outcome")
            if record["cache_hit"] and (record["model_calls"] or record["elapsed_seconds"]):
                raise ValueError("Cached generation cannot incur inference cost")
        if set(row["gates"]) != set(meta["gates"]):
            raise ValueError("Unexpected gate fields")
        for gate, units in row["gates"].items():
            if set(units) != set(gate_units(gate, meta["evidence_units"])):
                raise ValueError("Unexpected evidence units")
            for record in units.values():
                derivation_fields = set(DERIVATION_DEFAULTS) if gate == "derivation" else set()
                quote_fields = {"quote_count", "quote_missing"}
                if not quote_fields.intersection(record):
                    derivation_fields -= quote_fields  # Pre-counter derivation results remain valid.
                if "format_repaired" not in record:
                    derivation_fields.discard("format_repaired")  # Optional in older results.
                _diagnostics(record, GATE_FIELDS | derivation_fields)
                if gate == "derivation":
                    if "format_repaired" in record and type(record["format_repaired"]) is not bool:
                        raise ValueError("Invalid derivation repair flag")
                    if quote_fields.intersection(record) and (
                            any(type(record[key]) is not int or record[key] < 0 for key in quote_fields)
                            or record["quote_missing"] > record["quote_count"]):
                        raise ValueError("Invalid derivation quote counts")
                    for flag in ("comparison_used", "comparison_overrode"):
                        if type(record[flag]) is not bool:
                            raise ValueError("Invalid derivation comparison flag")
                    for flag in ("string_agree", "model_agree"):
                        if record[flag] is not None and type(record[flag]) is not bool:
                            raise ValueError("Invalid derivation agreement flag")
                if (record["verdict"] not in {"TRUE", "FALSE", "UNKNOWN"}
                        or not isinstance(record["reason_codes"], list)
                        or safe_codes(record["reason_codes"]) != record["reason_codes"]):
                    raise ValueError("Unexpected verdict/reason code")
                if gate == "condition" and record["verdict"] == "FALSE":
                    raise ValueError("Condition judgments cannot refute an answer")
                if gate == "derivation" and record["verdict"] == "FALSE":
                    raise ValueError("Derivation judgments cannot refute an answer")
                if record["model_error"] and record["verdict"] != "UNKNOWN":
                    raise ValueError("Model errors must abstain")
                base = row["rag"]["classification"]
                expected = base if base == "model_abstain" or record["verdict"] == "TRUE" else "gate_withheld_" + base
                if record["classification"] != expected or record["skipped"] != (base == "model_abstain"):
                    raise ValueError("Gate must share the RAG answer")
                if record["skipped"] and (record["model_calls"] or record["elapsed_seconds"]
                        or record["verdict"] != "UNKNOWN" or record["model_error"] or record["format_error"]
                        or record["reason_codes"]):
                    raise ValueError("Abstained answers cannot call gates")
            if gate in {"condition", "derivation"} and "sentence" in units:
                expected = {**units["passage"], "model_calls": 0, "elapsed_seconds": 0.0}
                if units["sentence"] != expected:
                    raise ValueError(f"{gate.capitalize()} sentence results must copy passage without inference cost")
    if graded:
        for arm, counts in meta["regraded"].items():
            asked = sum(row[arm]["classification_string"] == "wrong" for row in result["rows"])
            flipped = sum(row[arm]["classification_string"] != row[arm]["classification"]
                          for row in result["rows"])
            if counts["asked"] != asked or counts["flipped"] != flipped:
                raise ValueError("Regraded counts must match result rows")
    metrics = result["metrics"]
    if set(metrics) != {"closed", "rag", "rag+gate", "bootstrap", "retrieval_hit_rate"}:
        raise ValueError("Unexpected metrics")
    if metrics["bootstrap"] != {"repeats": 1000, "seed": 13, "unit": "question"}:
        raise ValueError("Invalid bootstrap configuration")
    numeric = {key: value for key, value in metrics.items() if key not in {"bootstrap", "rag+gate", "closed", "rag"}}
    _finite_tree(numeric)
    def check_summary(summary, gated=False):
        if set(summary) != SUMMARY_FIELDS | ({"random_baseline"} if gated else set()):
            raise ValueError("Unexpected summary fields")
        if set(summary["ci95"]) != CI_FIELDS:
            raise ValueError("Unexpected confidence interval fields")
        if gated and set(summary["random_baseline"]) != RANDOM_FIELDS:
            raise ValueError("Unexpected random baseline fields")
        _finite_tree(summary)
    check_summary(metrics["closed"])
    check_summary(metrics["rag"])
    if set(metrics["rag+gate"]) != set(meta["gates"]):
        raise ValueError("Unexpected gate metrics")
    for gate, units in metrics["rag+gate"].items():
        if set(units) != set(gate_units(gate, meta["evidence_units"])):
            raise ValueError("Unexpected unit metrics")
        for summary in units.values():
            check_summary(summary, True)


def write_result(result, output):
    validate_result(result)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(QA_DATASETS), default=DATASET)
    parser.add_argument("--split", help="Dataset default split when omitted")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--context", choices=(*CONTEXTS, "all"), default="all")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--gates", default="structural")
    parser.add_argument("--evidence-unit", choices=(*UNITS, "both"), default="passage")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--require-cached-generation", action="store_true",
                        help="Fail before any model execution if any generation cache entry is missing")
    parser.add_argument("--gate-cache", type=Path, help="Private JSONL cache of raw gate completions")
    parser.add_argument("--derivation-no-require-quotes", action="store_true",
                        help="Record quote checks without requiring matches for derivation agreement")
    parser.add_argument("--derivation-structured-output", action="store_true",
                        help="Request derivation responses with a JSON schema")
    parser.add_argument("--llm-base-url", default=os.environ.get("HCURE_LLM_BASE_URL"))
    parser.add_argument("--llm-model", default=os.environ.get("HCURE_LLM_MODEL"))
    parser.add_argument("--gate-llm-base-url", help="Gate endpoint (default: --llm-base-url)")
    parser.add_argument("--gate-llm-model", help="Gate model (default: --llm-model)")
    parser.add_argument("--llm-timeout", type=float, default=60)
    parser.add_argument("--nli-model-path", type=Path)
    parser.add_argument("--nli-threshold", type=float, default=.5)
    parser.add_argument("--minicheck-model-path", type=Path)
    parser.add_argument("--minicheck-threshold", type=float, default=.5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tag", help="Append an ASCII alphanumeric, underscore or hyphen result tag")
    args = parser.parse_args(argv)
    try:
        split = QA_DATASETS[args.dataset][1][0] if args.split is None else args.split
        if split not in QA_DATASETS[args.dataset][1]:
            raise ValueError("Unsupported dataset/split")
        language = QA_DATASETS[args.dataset][2]
        gates = [name.strip() for name in args.gates.split(",")]
        contexts = CONTEXTS if args.context == "all" else (args.context,)
        units = UNITS if args.evidence_unit == "both" else (args.evidence_unit,)
        if not gates or len(set(gates)) != len(gates) or set(gates) - set(GATES):
            raise ValueError("gates must be a comma-separated selection of supported gates")
        if args.k < 1 or (args.limit is not None and args.limit < 1):
            raise ValueError("k and limit must be positive")
        if args.output is not None and len(contexts) != 1:
            raise ValueError("--output requires one context; all uses one default file per context")
        if args.tag is not None and re.fullmatch(r"[A-Za-z0-9_-]+", args.tag) is None:
            raise ValueError("tag must contain only ASCII letters, digits, underscores or hyphens")
        if not 0 <= args.nli_threshold <= 1:
            raise ValueError("nli-threshold must be finite and between 0 and 1")
        if not 0 <= args.minicheck_threshold <= 1:
            raise ValueError("minicheck-threshold must be finite and between 0 and 1")
        if "minicheck" in gates:
            if language != "en":
                raise ValueError("MiniCheck requires language=en; this dataset is unsupported")
            if args.minicheck_model_path is None or not args.minicheck_model_path.is_dir():
                raise ValueError("MiniCheck requires an existing local --minicheck-model-path")
        validate_llm_options(args.llm_base_url, args.llm_model, args.llm_timeout)
        gate_base_url = args.llm_base_url if args.gate_llm_base_url is None else args.gate_llm_base_url
        gate_model = args.llm_model if args.gate_llm_model is None else args.gate_llm_model
        validate_llm_options(gate_base_url, gate_model, args.llm_timeout)
        needs_nli = bool(set(gates) & {"nli", "consensus"})
        if needs_nli and (args.nli_model_path is None or not args.nli_model_path.is_dir()):
            raise ValueError("NLI gates require an existing local --nli-model-path; no download is attempted")
        suffix = "_" + args.tag if args.tag is not None else ""
        outputs = {context: args.output or ROOT / "eval/results/threeway" / (
            f"{safe_name(args.llm_model)}_{args.dataset}_{context}_k{args.k}{suffix}.json") for context in contexts}
        if any(file.exists() or file.is_symlink() for file in outputs.values()):
            raise ValueError("Result already exists; use a new output path")
        cache_file = args.cache or ROOT / ".cache/threeway" / (safe_name(args.llm_model) + ".jsonl")
        cache = GenerationCache(cache_file)
        if any(cache_file.resolve() == file.resolve() for file in outputs.values()):
            raise ValueError("Cache and result paths must differ")
        if args.gate_cache is not None:
            # Use exactly the generation cache's private-path policy, including symlinks.
            gate_cache_file = private_path(args.gate_cache)
            if gate_cache_file in {cache_file.resolve(), *(file.resolve() for file in outputs.values())}:
                raise ValueError("Gate cache, generation cache and result paths must differ")
        sample = load_sample(args.sample, args.data_root, args.dataset, split)
        corpus_rows = load_rows(args.data_root, args.dataset, split)
        by_id = {row["id"]: row for row in corpus_rows}
        if set(sample["ids"]) - set(by_id):
            raise ValueError("Sample contains IDs absent from this dataset/split")
        dataset = [by_id[identifier] for identifier in sample["ids"][:args.limit]]
        index_options = {"language": language} if language != "en" else {}
        index = BM25((row["knowledge"] for row in corpus_rows), **index_options)
        if args.require_cached_generation:
            require_cached_generation(dataset, index, contexts=contexts, k=args.k,
                                      model=args.llm_model, cache=cache)
        client = create_llm_client(args.llm_base_url, args.llm_model, args.llm_timeout)
        gate_client = (client if (gate_base_url, gate_model) == (args.llm_base_url, args.llm_model) else
                       create_llm_client(gate_base_url, gate_model, args.llm_timeout))
        gate_cache = (GateCacheClient(gate_client, gate_model, args.gate_cache)
                      if args.gate_cache is not None else None)
        if gate_cache is not None:
            gate_client = gate_cache
        nli = NLIJudge(args.nli_model_path, args.nli_threshold) if needs_nli else None
        judges = {}
        for gate in gates:
            judges[gate] = (StructuralVerifier() if gate == "structural" else RawGate(gate_client)
                            if gate == "llm-raw" else nli if gate == "nli" else
                            MiniCheckGate(args.minicheck_model_path, args.minicheck_threshold)
                            if gate == "minicheck" else
                            QuestionConditionJudge(gate_client) if gate == "condition" else
                            QuestionDerivationJudge(gate_client, require_quotes=not args.derivation_no_require_quotes,
                                                    structured_output=args.derivation_structured_output)
                            if gate == "derivation" else
                            ConsensusVerifier([LLMRelationJudge(gate_client), nli]))
        gate_cache_hits = {}
        rows = evaluate_rows(dataset, index, client=client, model=args.llm_model, contexts=contexts,
                             k=args.k, gates=judges, evidence_units=units, cache=cache,
                             gate_cache=gate_cache, gate_cache_hits=gate_cache_hits, language=language,
                             require_cached=args.require_cached_generation)
        for context in contexts:
            result = build_result(rows[context], model=args.llm_model, gate_model=gate_model,
                                  context=context, k=args.k,
                                  sample=sample, sample_file=args.sample, gates=gates, evidence_units=units,
                                  nli_model=args.nli_model_path.name if needs_nli else None,
                                  nli_threshold=args.nli_threshold,
                                  minicheck_model=(args.minicheck_model_path.name if "minicheck" in gates else None),
                                  minicheck_threshold=args.minicheck_threshold,
                                  gate_cache_hits=gate_cache_hits[context],
                                  derivation_require_quotes=not args.derivation_no_require_quotes,
                                  derivation_structured_output=args.derivation_structured_output)
            write_result(result, outputs[context])
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    for file in outputs.values():
        print(json.dumps({"output": file.name, "n": len(dataset)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

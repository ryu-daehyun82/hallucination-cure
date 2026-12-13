"""Run a baseline using only local checkpoint files; no model downloads."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from eval.baselines.core import (evaluate_baseline, load_dataset, load_evidence, model_folder_name,
                                 validate_name, validate_threshold)
from eval.baselines.retrieval import validate_retrieval
from eval.baselines.scorers import MiniCheckScorer, NLIScorer


def create_scorer(model_type, model_path, device=None, batch_size=32):
    cls = NLIScorer if model_type == "nli" else MiniCheckScorer
    return cls(model_path, device=device, batch_size=batch_size)


def print_summary(result):
    print("group\tcorrect\twithheld\topposite")
    print("TOTAL\t{correct}\t{withheld}\t{opposite}".format(**result["totals"]))
    for lang, counts in sorted(result["by_lang"].items()):
        print(f"lang:{lang}\t{counts['correct']}\t{counts['withheld']}\t{counts['opposite']}")
    print("threshold\tcorrect\twithheld\topposite\tcoverage\trisk")
    for row in result["sweep"]:
        risk = "null" if row["risk"] is None else f"{row['risk']:.4f}"
        print(("{threshold:g}\t{correct}\t{withheld}\t{opposite}\t{coverage:.4f}\t"
               .format(**row)) + risk)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-type", required=True, choices=("nli", "minicheck"))
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--kb", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--retrieval", choices=("all", "lexical"), default="all",
                        help="default: all; lexical ranks the combined true/false evidence pool")
    parser.add_argument("--top-k", type=int, default=1,
                        help="maximum retrieved evidence count (lexical only; default: 1)")
    parser.add_argument("--device", choices=("mps", "cpu"), default=None,
                        help="default: mps if available, otherwise cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--name")
    args = parser.parse_args(argv)
    try:
        validate_threshold(args.threshold)
        validate_retrieval(args.retrieval, args.top_k)
        name = validate_name(args.name if args.name is not None else model_folder_name(args.model_path))
        if args.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not args.model_path.expanduser().is_dir():
            raise ValueError("model_path must be an existing local directory")
        dataset, evidence = load_dataset(args.dataset), load_evidence(args.kb)
        scorer = create_scorer(args.model_type, args.model_path, args.device, args.batch_size)
        result = evaluate_baseline(dataset, evidence, scorer, model_type=args.model_type,
                                   model_path=args.model_path, name=name, threshold=args.threshold,
                                   retrieval=args.retrieval, top_k=args.top_k)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    suffix = "" if args.retrieval == "all" else f"_{args.retrieval}-k{args.top_k}"
    output = args.output or ROOT / "eval/results/baselines" / f"{name}{suffix}_{args.dataset.stem}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print_summary(result)
    print("JSON:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

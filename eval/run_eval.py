"""Offline by default. --judge is explicit; tests use only fake model clients."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallucination_cure import (Cure, CureConfig, JsonFactSource, LanguageManager,
                               LLMJudgeVerifier, OpenAICompatClient, StructuralVerifier)


def _judge_stats(verifier):
    calls = getattr(verifier, "model_calls", 0)
    guards = Counter(getattr(verifier, "guard_counts", {}))
    for child in getattr(verifier, "verifiers", ()):
        child_calls, child_guards = _judge_stats(child)
        calls += child_calls
        guards.update(child_guards)
    return calls, guards


def evaluate(cure, dataset):
    results = []
    categories = defaultdict(lambda: {"correct": 0, "withheld": 0, "opposite": 0})
    model_calls = 0
    guard_reasons = Counter()
    exact_pass = safe_pass = failures = 0
    for row in dataset:
        before_calls, before_guards = _judge_stats(cure.verifier)
        report = cure.check(row["text"], lang=row["lang"])
        after_calls, after_guards = _judge_stats(cure.verifier)
        row_calls = after_calls - before_calls
        row_guards = after_guards - before_guards
        model_calls += row_calls
        guard_reasons.update(row_guards)
        if len(report.claims) != 1:
            raise ValueError("Probe rows must produce exactly one claim: " + row["id"])
        result = report.claims[0]
        actual = result.verdict.value
        if "accept" in row:
            accepted = row["accept"]
            if (not isinstance(accepted, list) or not accepted
                    or any(not isinstance(value, str) or value not in {"TRUE", "FALSE", "UNKNOWN"}
                           for value in accepted)
                    or row["expect"] not in accepted):
                raise ValueError("Invalid accept verdicts: " + row["id"])
            passed = actual in accepted
            outcome = ("opposite" if not passed else "withheld"
                       if actual == "UNKNOWN" and row["expect"] != "UNKNOWN" else "correct")
        else:
            outcome = "correct" if actual == row["expect"] else "withheld" if actual == "UNKNOWN" else "opposite"
            passed = actual == row["expect"] if row["rule_min"] == "exact" else outcome != "opposite"
        categories[row["category"]][outcome] += 1
        exact_pass += bool(passed and row["rule_min"] == "exact")
        safe_pass += bool(passed and row["rule_min"] == "safe")
        failures += not passed
        results.append({**row, "actual": actual, "outcome": outcome, "passed": passed,
                        "verifier": result.verifier, "evidence_id": result.matched_id,
                        "evidence_text": result.matched_text, "reasons": result.reasons,
                        "model_calls": row_calls, "guard_reasons": dict(row_guards)})
    totals = {key: sum(c[key] for c in categories.values()) for key in ("correct", "withheld", "opposite")}
    return {"rows": results, "categories": dict(categories), "totals": totals,
            "exact_pass": exact_pass, "safe_pass": safe_pass, "failures": failures,
            "model_calls": model_calls, "guard_withheld": sum(guard_reasons.values()),
            "guard_reasons": dict(guard_reasons)}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", required=True)
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--dataset", type=Path, default=ROOT / "eval/datasets/probe_v1.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or ROOT / "eval/results" / (args.dataset.stem + ".json")
    config = CureConfig.from_env()
    languages = LanguageManager(config)
    verifiers = [StructuralVerifier(languages, config)]
    if args.judge:
        verifiers.append(LLMJudgeVerifier(OpenAICompatClient(config=config), languages, config))
    cure = Cure([JsonFactSource(args.kb, languages=languages, config=config)], verifiers, config, languages)
    dataset = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = evaluate(cure, dataset)
    result["judge_enabled"] = args.judge
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("category\tcorrect\twithheld\topposite")
    for category, counts in result["categories"].items():
        print("%s\t%d\t%d\t%d" % (category, counts["correct"], counts["withheld"], counts["opposite"]))
    print("TOTAL\t{correct}\t{withheld}\t{opposite}".format(**result["totals"]))
    print("exact=%d safe=%d failures=%d" % (result["exact_pass"], result["safe_pass"], result["failures"]))
    print("model_calls=%d guard_withheld=%d" % (result["model_calls"], result["guard_withheld"]))
    for reason, count in sorted(result["guard_reasons"].items()):
        print("guard\t%s\t%d" % (reason, count))
    print("JSON:", output)
    return bool(result["failures"])


if __name__ == "__main__":
    raise SystemExit(main())

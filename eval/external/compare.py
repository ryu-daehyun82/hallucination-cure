"""Compare saved results and a uniform abstention baseline without inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from eval.external.metrics import grade, random_abstention_baseline


def _identity(result):
    rows = result["rows"]
    identity = {row["id"]: (row["expect"], row.get("lang")) for row in rows}
    if len(identity) != len(rows):
        raise ValueError("Duplicate result IDs")
    for row in rows:
        grade(row["expect"], row["actual"])
    return identity


def comparison_table(results, baseline):
    """results is a sequence of (display name, result payload) pairs."""
    identity = _identity(baseline)
    baseline_rows = baseline["rows"]
    baseline_decided = sum(row["actual"] != "UNKNOWN" for row in baseline_rows)
    lines = ["| 결과 | 정답 | 보류 | 반대로 틀림 | 판정 비율 | 판정 중 오류율 | 무작위 보류 기대 반대로 틀림 (5–95%) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in results:
        if _identity(result) != identity or any(
                result.get("meta", {}).get(key) != baseline.get("meta", {}).get(key)
                for key in ("dataset", "split")):
            raise ValueError("Results must contain the same dataset, split, IDs and expected labels")
        rows = result["rows"]
        counts = Counter(grade(row["expect"], row["actual"]) for row in rows)
        decided = sum(row["actual"] != "UNKNOWN" for row in rows)
        coverage = f"{decided / len(rows):.2%}" if rows else "N/A"
        risk = f"{counts['opposite'] / decided:.2%}" if decided else "N/A"
        if decided > baseline_decided:
            random_opposite = "N/A (기준보다 판정 많음)"
        else:
            p = 1 - decided / baseline_decided if baseline_decided else 0
            estimate = random_abstention_baseline(baseline_rows, p)["outcomes"]["opposite"]
            random_opposite = f"{estimate['mean']:.2f} ({estimate['low']:.2f}–{estimate['high']:.2f})"
        name = str(name).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        lines.append(f"| {name} | {counts['correct']} | {counts['withheld']} | {counts['opposite']} | "
                     f"{coverage} | {risk} | {random_opposite} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        paths = args.results
        if args.baseline.resolve() not in {path.resolve() for path in paths}:
            paths = [args.baseline, *paths]
        results = [(path.stem, json.loads(path.read_text(encoding="utf-8"))) for path in paths]
        table = comparison_table(results, baseline)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(table)
    print("\n무작위 보류: 기준 결과의 TRUE/FALSE 중 같은 수를 균등 추출해 UNKNOWN으로 바꿈. "
          "시드 13, 1000회 평균과 5–95% 모의 구간.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

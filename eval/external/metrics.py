"""Strict three-label grading and seeded percentile bootstrap, pure Python."""

from collections import Counter
import math
import random

from eval.baselines.core import SWEEP_THRESHOLDS, decide, score_row, validate_threshold

VERDICTS = ("TRUE", "FALSE", "UNKNOWN")


def grade(expect, actual):
    if expect not in VERDICTS or actual not in VERDICTS:
        raise ValueError("Invalid verdict")
    return score_row({"id": "external", "expect": expect, "rule_min": "exact"}, actual)["outcome"]


def _percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def bootstrap_ci(rows, *, iterations=1000, seed=13):
    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    flags = [(int(row["expect"] == row["actual"]), int(row["actual"] != "UNKNOWN"),
              int(grade(row["expect"], row["actual"]) == "opposite")) for row in rows]
    values = {"accuracy": [], "coverage": [], "risk": []}
    rng = random.Random(seed)
    if flags:
        for _ in range(iterations):
            correct = decided = opposite = 0
            for c, d, o in rng.choices(flags, k=len(flags)):
                correct += c
                decided += d
                opposite += o
            values["accuracy"].append(correct / len(flags))
            values["coverage"].append(decided / len(flags))
            if decided:
                values["risk"].append(opposite / decided)
    return {"method": "item_percentile", "confidence": 0.95, "iterations": iterations,
            "seed": seed,
            **{key: {"low": _percentile(items, 0.025), "high": _percentile(items, 0.975),
                     "defined_resamples": len(items)} for key, items in values.items()}}


def calculate_metrics(rows, *, iterations=1000, seed=13):
    rows = list(rows)
    confusion = {expect: dict.fromkeys(VERDICTS, 0) for expect in VERDICTS}
    counts = dict.fromkeys(("correct", "withheld", "opposite"), 0)
    for row in rows:
        counts[grade(row["expect"], row["actual"])] += 1
        confusion[row["expect"]][row["actual"]] += 1
    n = len(rows)
    decided = sum(row["actual"] != "UNKNOWN" for row in rows)
    elapsed = sum(row.get("elapsed_seconds", 0.0) for row in rows)
    return {"n": n, "confusion_matrix": confusion,
            "confusion_axes": {"rows": "expect", "columns": "actual"},
            "label_distribution": dict(Counter(row["expect"] for row in rows)),
            "outcomes": counts, "accuracy": counts["correct"] / n if n else None,
            "coverage": decided / n if n else None,
            "risk": counts["opposite"] / decided if decided else None,
            "total_seconds": elapsed,
            "mean_seconds_per_item": elapsed / n if n else None,
            "mean_seconds_per_decided_item": (
                sum(row.get("elapsed_seconds", 0.0) for row in rows if row["actual"] != "UNKNOWN")
                / decided if decided else None),
            "ci95": bootstrap_ci(rows, iterations=iterations, seed=seed)}


def threshold_sweep(rows, thresholds=SWEEP_THRESHOLDS, *, iterations=1000, seed=13):
    """Replay maxima without inference. Empty evidence stays UNKNOWN even at zero."""
    result = []
    for threshold in thresholds:
        validate_threshold(threshold)
        replayed = [{**row, "actual": (
            decide(row["scores"]["s_true"], row["scores"]["s_false"], threshold)
            if row["evidence_count"] else "UNKNOWN")} for row in rows]
        result.append({"threshold": threshold,
                       **calculate_metrics(replayed, iterations=iterations, seed=seed)})
    return result


def random_abstention_baseline(rows, p, *, iterations=1000, seed=13):
    """Withhold round(p * decided) uniformly chosen decisions in each simulation.

    Existing UNKNOWNs stay unchanged. Counts follow grade(), so withholding a
    decision whose expected label is UNKNOWN makes it correct, not withheld.
    Intervals are simulation percentiles (5--95%), not confidence intervals.
    Input rows are never modified.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p must be a finite proportion between 0 and 1")
    if type(iterations) is not int or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    rows = list(rows)
    original = Counter(grade(row["expect"], row["actual"]) for row in rows)
    decisions = [row for row in rows if row["actual"] != "UNKNOWN"]
    remove = round(p * len(decisions))
    deltas = [(grade(row["expect"], row["actual"]), grade(row["expect"], "UNKNOWN"))
              for row in decisions]
    rng = random.Random(seed)
    values = {key: [] for key in ("correct", "withheld", "opposite")}
    for _ in range(iterations):
        counts = original.copy()
        for before, after in rng.sample(deltas, remove):
            counts[before] -= 1
            counts[after] += 1
        for key in values:
            values[key].append(counts[key])
    return {"method": "uniform_fixed_count", "p": p, "iterations": iterations, "seed": seed,
            "decided_before": len(decisions), "decided_after": len(decisions) - remove,
            "removed": remove, "interval": 0.90,
            "outcomes": {key: {"mean": sum(items) / iterations,
                               "low": _percentile(items, 0.05),
                               "high": _percentile(items, 0.95)}
                         for key, items in values.items()}}

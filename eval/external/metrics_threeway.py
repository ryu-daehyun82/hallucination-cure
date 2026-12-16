"""Paired question bootstrap and matched-count random withholding, offline."""
from collections import Counter
import random

CLASSES = ("correct", "wrong", "model_abstain", "gate_withheld_correct", "gate_withheld_wrong")


def _ratio(n, d):
    return n / d if d else None


def _interval(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    def percentile(p):
        index = (len(values) - 1) * p
        lower = int(index)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (index - lower)
    return [percentile(.025), percentile(.975)]


def counts_metrics(classes, base_classes=None):
    counts = Counter(classes)
    if set(counts) - set(CLASSES):
        raise ValueError("Invalid classification")
    n, delivered = len(classes), counts["correct"] + counts["wrong"]
    metrics = {key: counts[key] for key in CLASSES}
    metrics.update(n=n, delivered=delivered, wrong_rate_all=_ratio(counts["wrong"], n),
                   wrong_rate_delivered=_ratio(counts["wrong"], delivered), answer_rate=_ratio(delivered, n),
                   wrong_reduction=None, correct_retention=None, gate_precision=None, gate_recall=None)
    if base_classes is not None:
        if len(base_classes) != n:
            raise ValueError("Paired outcomes must have equal length")
        base = Counter(base_classes)
        ratio = _ratio(counts["wrong"], base["wrong"])
        withheld = counts["gate_withheld_correct"] + counts["gate_withheld_wrong"]
        metrics.update(wrong_reduction=1 - ratio if ratio is not None else None,
                       correct_retention=_ratio(counts["correct"], base["correct"]),
                       gate_precision=_ratio(counts["gate_withheld_wrong"], withheld),
                       gate_recall=_ratio(counts["gate_withheld_wrong"], base["wrong"]))
    return metrics


def random_baseline(base_classes, classes, *, repeats=1000, seed=13):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be positive")
    base = Counter(base_classes)
    count = Counter(classes)
    delivered = base["correct"] + base["wrong"]
    withheld = count["gate_withheld_correct"] + count["gate_withheld_wrong"]
    if len(base_classes) != len(classes) or withheld > delivered:
        raise ValueError("Invalid paired withholding counts")
    expected = base["wrong"] * (1 - withheld / delivered) if delivered else None
    rng = random.Random(seed)
    simulations = ([base["wrong"] - sum(i < base["wrong"] for i in rng.sample(range(delivered), withheld))
                    for _ in range(repeats)] if delivered else [])
    interval = _interval(simulations)
    return {"repeats": repeats, "seed": seed, "delivered_b": delivered, "withheld": withheld,
            "expected_remaining_wrong": expected, "simulation_interval_95": interval,
            "actual_remaining_wrong": count["wrong"],
            "better_than_random": count["wrong"] < interval[0] if interval is not None else None}


def calculate_metrics(rows, *, repeats=1000, seed=13):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be positive")
    paths = [("closed", None, None), ("rag", None, None)]
    if rows:
        paths += [("rag+gate", gate, unit) for gate, units in rows[0]["gates"].items() for unit in units]
    base = [row["rag"]["classification"] for row in rows]
    classes, summaries = {}, {}
    for path in paths:
        arm, gate, unit = path
        records = [row[arm] if gate is None else row["gates"][gate][unit] for row in rows]
        classes[path] = [r["classification"] for r in records]
        summary = counts_metrics(classes[path], base if gate is not None else None)
        # C inherits B's generation cost. Its own calls/timing measure only the gate.
        generation = [row["rag"] if gate is not None else row[arm] for row in rows]
        summary.update(format_error=sum(r["format_error"] or (gate is not None and g["format_error"])
                                        for r, g in zip(records, generation)),
                       model_errors=sum(r["model_error"] or g["model_error"] for r, g in zip(records, generation)),
                       generation_model_calls_per_question=_ratio(sum(g["model_calls"] for g in generation), len(rows)),
                       gate_model_calls_per_question=_ratio(sum(r["model_calls"] for r in records)
                                                            if gate is not None else 0, len(rows)),
                       generation_seconds_per_question=_ratio(sum(g["elapsed_seconds"] for g in generation), len(rows)),
                       gate_seconds_per_question=_ratio(sum(r["elapsed_seconds"] for r in records)
                                                        if gate is not None else 0, len(rows)),
                       cache_hits=sum(g["cache_hit"] for g in generation))
        summary["model_calls_per_question"] = _ratio(
            sum(g["model_calls"] for g in generation) + (sum(r["model_calls"] for r in records)
                                                        if gate is not None else 0), len(rows))
        if gate is not None:
            summary["random_baseline"] = random_baseline(base, classes[path], repeats=repeats, seed=seed)
        summaries[path] = summary
    ci_keys = ("wrong_rate_all", "wrong_reduction", "correct_retention")
    samples = {path: {key: [] for key in ci_keys} for path in paths}
    rng = random.Random(seed)
    for _ in range(repeats):
        indices = [rng.randrange(len(rows)) for _ in rows]
        sampled_base = [base[i] for i in indices]
        for path in paths:
            point = counts_metrics([classes[path][i] for i in indices], sampled_base if path[1] else None)
            for key in ci_keys:
                samples[path][key].append(point[key])
    result = {"closed": None, "rag": None, "rag+gate": {},
              "bootstrap": {"repeats": repeats, "seed": seed, "unit": "question"},
              "retrieval_hit_rate": (_ratio(sum(r["retrieval_hit"] for r in rows), len(rows))
                                     if rows and rows[0]["context"] == "retrieved" else None)}
    for (arm, gate, unit), summary in summaries.items():
        summary["ci95"] = {key: _interval(values) for key, values in samples[arm, gate, unit].items()}
        if gate is None:
            result[arm] = summary
        else:
            result[arm].setdefault(gate, {})[unit] = summary
    return result

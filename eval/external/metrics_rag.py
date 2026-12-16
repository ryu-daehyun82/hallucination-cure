"""Detection/removal metrics, answer-cluster bootstrap and matched-count random flags."""
import random


def _ratio(n, d):
    return n / d if d else None


def detection_metrics(labels, flags):
    if len(labels) != len(flags) or any(type(v) is not bool for v in [*labels, *flags]):
        raise ValueError("Detection labels and flags must be equally sized boolean lists")
    tp = sum(label and flag for label, flag in zip(labels, flags))
    positives, flagged = sum(labels), sum(flags)
    negatives = len(labels) - positives
    return {"n": len(labels), "hallucinated": positives, "flagged": flagged,
            "recall": _ratio(tp, positives), "precision": _ratio(tp, flagged),
            "f1": _ratio(2 * tp, positives + flagged),
            "false_alarm_rate": _ratio(flagged - tp, negatives)}


def _point(rows):
    answer = detection_metrics([r["answer_hallucinated"] for r in rows], [r["flagged"] for r in rows])
    sentences = [s for r in rows for s in r["sentences"]]
    labeled = [s for s in sentences if s["hallucinated"] is not None]
    sentence = (detection_metrics([s["hallucinated"] for s in labeled], [s["flagged"] for s in labeled])
                if labeled else None)
    # 1 - remaining hallucinated sentences / original hallucinated sentences.
    reduction = (sentence["recall"] if sentence else None)
    normal = [s for s in labeled if not s["hallucinated"]]
    return {"answer": answer, "sentence": sentence, "hallucination_reduction": reduction,
            "normal_sentence_removal_rate": _ratio(sum(s["flagged"] for s in normal), len(normal)),
            "seconds_per_sentence": _ratio(sum(s["elapsed_seconds"] for s in sentences), len(sentences)),
            "model_calls_per_sentence": _ratio(sum(s["model_calls"] for s in sentences), len(sentences))}


def _interval(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return [None, None]
    def percentile(p):
        index = (len(values) - 1) * p
        lo = int(index)
        hi = min(lo + 1, len(values) - 1)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)
    return [percentile(.025), percentile(.975)]


def random_baseline(rows, *, repeats=1000, seed=13):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be positive")
    sentences = [(ri, s) for ri, row in enumerate(rows) for s in row["sentences"]]
    eligible = [i for i, (_, s) in enumerate(sentences) if s["assertive"]]
    count = sum(s["flagged"] for _, s in sentences)
    if count > len(eligible):
        raise ValueError("Non-assertions cannot be flagged")
    rng, answer_recalls, sentence_recalls = random.Random(seed), [], []
    labeled = [(i, s) for i, (_, s) in enumerate(sentences) if s["hallucinated"] is not None]
    positives = sum(s["hallucinated"] for _, s in labeled)
    for _ in range(repeats):
        selected = set(rng.sample(eligible, count))
        flagged_answers = {ri for i, (ri, _) in enumerate(sentences) if i in selected}
        answer_recalls.append(_ratio(sum(r["answer_hallucinated"] and i in flagged_answers
                                         for i, r in enumerate(rows)),
                                     sum(r["answer_hallucinated"] for r in rows)))
        sentence_recalls.append(_ratio(sum(s["hallucinated"] and i in selected for i, s in labeled), positives))
    def summary(values):
        valid = [v for v in values if v is not None]
        return {"mean": sum(valid) / len(valid) if valid else None,
                "simulation_interval_95": _interval(values)}
    return {"repeats": repeats, "seed": seed, "flagged_sentences": count,
            "eligible_sentences": len(eligible), "answer_recall": summary(answer_recalls),
            "sentence_recall": summary(sentence_recalls),
            "hallucination_reduction": summary(sentence_recalls)}


def calculate_metrics(rows, *, repeats=1000, seed=13):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be positive")
    point = _point(rows)
    paths = [(group, key) for group in ("answer", "sentence") if point[group] is not None
             for key in ("recall", "precision", "f1", "false_alarm_rate")]
    paths += [(None, key) for key in ("hallucination_reduction", "normal_sentence_removal_rate",
                                     "seconds_per_sentence", "model_calls_per_sentence")]
    values = {path: [] for path in paths}
    rng = random.Random(seed)
    for _ in range(repeats):
        estimate = _point([rng.choice(rows) for _ in rows])
        for group, key in paths:
            values[group, key].append(estimate[group][key] if group and estimate[group] is not None
                                      else None if group else estimate[key])
    ci = {}
    for (group, key), samples in values.items():
        if group:
            ci.setdefault(group, {})[key] = _interval(samples)
        else:
            ci[key] = _interval(samples)
    return {**point, "ci95": ci, "bootstrap": {"repeats": repeats, "seed": seed, "unit": "answer"},
            "random_baseline": random_baseline(rows, repeats=repeats, seed=seed)}

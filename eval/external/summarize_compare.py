"""Offline paired comparisons of public graded outcomes; no source text or models."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from eval.external.metrics_threeway import _interval, counts_metrics, random_baseline
from eval.external.run_threeway import validate_result

BOOTSTRAPS = 10_000
DEV_SEEDS = {"halueval_qa_full": {13, 14, 15}, "squad_v2": {13}, "korquad_v1": {13, 14}}
CONFIRM_SEEDS = {"squad_v2": {16}, "korquad_v1": {16}}
GROUP_FIELDS = ("dataset", "split", "model", "context", "k", "seed")


def _gate_config(meta, gate):
    if gate == "nli":
        return {"model": meta["nli_model"], "threshold": meta["nli_threshold"]}
    if gate == "minicheck":
        return {"model": meta["minicheck_model"], "threshold": meta["minicheck_threshold"]}
    if gate in {"llm-raw", "condition", "derivation", "consensus"}:
        config = {"model": meta.get("gate_model", meta["model"])}
        names = {"llm-raw": ("llm-raw",), "condition": ("condition",),
                 "derivation": ("derivation", "answer_equivalence"), "consensus": ("relation",)}[gate]
        config["prompt_hashes"] = {name: meta["prompt_hashes"][name] for name in names}
        if gate == "derivation":
            config.update(require_quotes=meta.get("derivation_require_quotes", True),
                          structured_output=meta.get("derivation_structured_output", False))
        if gate == "consensus":
            config.update(nli_model=meta["nli_model"], nli_threshold=meta["nli_threshold"])
        return config
    return {"tool_version": meta["tool_version"]}


def _identity(left, right):
    """Check every available identity; legacy files explicitly remain unverified."""
    verified = True
    for arm in ("closed", "rag"):
        for field in ("generation_key", "answer_hash"):
            a, b = left[arm].get(field), right[arm].get(field)
            if a is not None and b is not None and a != b:
                raise ValueError("Generation identity mismatch")
        verified &= "answer_hash" in left[arm] and "answer_hash" in right[arm]
    return bool(verified)


def align_results(results):
    """Merge gates by public question ID after validating generation and grading."""
    if not results:
        raise ValueError("At least one graded result is required")
    for result in results:
        validate_result(result)
        if "scoring" not in result["meta"]:
            raise ValueError("Only graded results can be compared")
    first = results[0]
    meta = first["meta"]
    ids = sorted(row["id"] for row in first["rows"])
    rows = {row["id"]: row for row in first["rows"]}
    classes = {arm: [rows[i][arm]["classification"] for i in ids] for arm in ("closed", "rag")}
    configs, gate_verdicts, verified = {}, {}, set(ids)
    for result in results:
        other = result["meta"]
        fields = (*GROUP_FIELDS, "sample_n", "n", "scoring", "tool_version")
        if (any(meta[field] != other[field] for field in fields)
                or any(meta["prompt_hashes"][arm] != other["prompt_hashes"][arm] for arm in ("closed", "rag"))):
            raise ValueError("Sample, generation model or condition mismatch")
        if any(meta[field] != other[field]
                for field in ("grader_model", "grader_prompt_hash")):
            raise ValueError("Grading configuration mismatch; use grader agreement instead")
        aligned = {row["id"]: row for row in result["rows"]}
        if set(aligned) != set(ids):
            raise ValueError("Question ID mismatch")
        for identifier in ids:
            left, right = rows[identifier], aligned[identifier]
            if not _identity(left, right):
                verified.discard(identifier)
            if left["retrieval_hit"] != right["retrieval_hit"]:
                raise ValueError("Retrieval condition mismatch")
            if any(left[arm][field] != right[arm][field]
                   for arm in ("closed", "rag") for field in ("classification", "classification_string")):
                raise ValueError("Shared generation grades differ")
        for gate in other["gates"]:
            config = _gate_config(other, gate)
            for unit in aligned[ids[0]]["gates"][gate]:
                name = f"{gate}/{unit}"
                outcomes = [aligned[i]["gates"][gate][unit]["classification"] for i in ids]
                verdicts = [aligned[i]["gates"][gate][unit]["verdict"] for i in ids]
                if name in configs and (configs[name] != config or classes[name] != outcomes
                                        or gate_verdicts[name] != verdicts):
                    raise ValueError("Repeated gate has conflicting configuration or outcomes")
                configs[name], classes[name] = config, outcomes
                gate_verdicts[name] = verdicts
    names = ("closed", "rag", *sorted(configs))
    return {"meta": {field: meta[field] for field in GROUP_FIELDS}, "ids": ids,
            "classes": {name: classes[name] for name in names},
            "gate_configs": {name: configs[name] for name in sorted(configs)},
            "grader": {field: meta[field] for field in ("grader_model", "grader_prompt_hash")},
            "identity": {"status": "verified" if len(verified) == len(ids) else "unverified",
                         "verified_questions": len(verified), "n": len(ids)}}


def protocol_decision(split, wrong_difference_ci95, withheld_correct_difference):
    """Conservative symmetric dominance; development/combined data cannot establish superiority."""
    if split != "confirm" or wrong_difference_ci95 is None:
        return "구분되지 않는다"
    low, high = wrong_difference_ci95
    if high < 0 and withheld_correct_difference <= 0:
        return "낫다"
    if low > 0 and withheld_correct_difference >= 0:
        return "못하다"
    return "구분되지 않는다"


def _ratio(n, d):
    return n / d if d else None


def _reduction(wrong, base_wrong):
    return 1 - wrong / base_wrong if base_wrong else None


def summarize_aligned(aligned, *, split, seed=13, repeats=BOOTSTRAPS):
    """Paired question bootstrap. Repeated IDs in pooled samples form one cluster."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be positive")
    classes = aligned["classes"]
    names = list(classes)
    gate_names = sorted(aligned["gate_configs"], key=lambda x: (not x.startswith("derivation/"), x))
    pairs = list(combinations(gate_names, 2))
    counts = {name: counts_metrics(values) for name, values in classes.items()}
    samples = {name: {base: [] for base in ("closed", "rag")} for name in names}
    differences = {pair: [] for pair in pairs}
    clusters = defaultdict(list)
    for i, identifier in enumerate(aligned["ids"]):
        clusters[identifier].append(i)
    # Compress equal question vectors; sampling these with multiplicity is exactly
    # the same empirical question bootstrap, and avoids expanding every arm.
    vectors = Counter(tuple(sum(classes[name][i] == "wrong" for i in indices) for name in names)
                      for identifier, indices in sorted(clusters.items()))
    population, weights = list(vectors), list(vectors.values())
    positions = {name: i for i, name in enumerate(names)}
    rng = random.Random(seed)
    for _ in range(repeats):
        drawn = Counter(rng.choices(population, weights=weights, k=len(clusters)))
        wrong = [sum(vector[i] * count for vector, count in drawn.items()) for i in range(len(names))]
        for name in names:
            for base in ("closed", "rag"):
                samples[name][base].append(_reduction(wrong[positions[name]], wrong[positions[base]]))
        for left, right in pairs:
            differences[left, right].append(wrong[positions[left]] - wrong[positions[right]])
    arms = {}
    for name in names:
        c = counts[name]
        arms[name] = {key: c[key] for key in ("n", "correct", "wrong", "model_abstain",
            "gate_withheld_correct", "gate_withheld_wrong", "answer_rate", "wrong_rate_delivered")}
        arms[name]["withheld"] = c["n"] - c["delivered"]
        arms[name]["wrong_reduction"] = {base: {
            "estimate": _reduction(c["wrong"], counts[base]["wrong"]),
            "ci95": _interval(samples[name][base]),
            "defined_bootstraps": sum(value is not None for value in samples[name][base])}
            for base in ("closed", "rag")}
        if name in gate_names:
            arms[name]["correct_lost_per_wrong_removed"] = _ratio(
                c["gate_withheld_correct"], c["gate_withheld_wrong"])
            arms[name]["random_baseline"] = random_baseline(classes["rag"], classes[name],
                                                            repeats=repeats, seed=seed)
    comparisons = []
    for left, right in pairs:
        a, b = counts[left], counts[right]
        interval = _interval(differences[left, right])
        lost = a["gate_withheld_correct"] - b["gate_withheld_correct"]
        comparisons.append({"left": left, "right": right,
            "remaining_wrong_difference": a["wrong"] - b["wrong"], "ci95": interval,
            "withheld_correct_difference": lost,
            "correct_lost_per_wrong_removed": {name: arms[name]["correct_lost_per_wrong_removed"]
                                                for name in (left, right)},
            "decision": protocol_decision(split, interval, lost)})
    return {"sample_group": split, "meta": aligned["meta"], "grader": aligned["grader"],
            "identity": aligned["identity"], "gate_configs": aligned["gate_configs"],
            "bootstrap": {"repeats": repeats, "seed": seed, "unit": "question",
                          "unique_questions": len(clusters)}, "arms": arms, "comparisons": comparisons}


def _pool(groups):
    pooled = {key: groups[0][key] for key in ("meta", "grader", "gate_configs")}
    pooled["meta"] = {key: value for key, value in pooled["meta"].items() if key != "seed"}
    pooled["meta"]["seeds"] = sorted({g["meta"]["seed"] for g in groups})
    pooled["ids"] = [identifier for g in groups for identifier in g["ids"]]
    pooled["classes"] = {name: [c for g in groups for c in g["classes"][name]]
                         for name in groups[0]["classes"]}
    pooled["identity"] = {"status": "verified" if all(g["identity"]["status"] == "verified" for g in groups)
                          else "unverified", "verified_questions": sum(g["identity"]["verified_questions"] for g in groups),
                          "n": len(pooled["ids"])}
    return pooled


def _check_sample(meta, split):
    allowed = DEV_SEEDS if split == "dev" else CONFIRM_SEEDS
    if split not in {"dev", "confirm"} or meta["seed"] not in allowed.get(meta["dataset"], set()):
        raise ValueError("Sample seed is outside the fixed protocol group")
    if split == "confirm" and (meta["n"] != 300 or meta["sample_n"] != 300):
        raise ValueError("Confirmation samples must contain all 300 questions")
    if meta["context"] not in {"gold", "retrieved"} or meta["k"] != 3:
        raise ValueError("Comparison requires gold/retrieved with k=3")
    for gate in meta["gates"]:
        if gate in {"nli", "minicheck"} and meta[f"{gate}_threshold"] != .5:
            raise ValueError("Comparison requires the fixed 0.5 threshold")
        if gate == "llm-raw" and meta.get("gate_model", meta["model"]) != meta["model"]:
            raise ValueError("Self-check requires the generation model")
        if split == "confirm" and gate == "derivation" and (
                not meta.get("derivation_require_quotes", True)
                or not meta.get("derivation_structured_output", False)):
            raise ValueError("Confirmation requires default derivation with structured output")


def summarize_compare(dev=(), confirm=(), *, seed=13, repeats=BOOTSTRAPS):
    """Separate fixed development and confirmation samples, then descriptive totals."""
    summaries, aggregate = [], defaultdict(list)
    for split, results in (("dev", dev), ("confirm", confirm)):
        grouped = defaultdict(list)
        for result in results:
            validate_result(result)
            meta = result["meta"]
            _check_sample(meta, split)
            grouped[tuple(meta[field] for field in GROUP_FIELDS)].append(result)
        for key, values in sorted(grouped.items()):
            aligned = align_results(values)
            summaries.append(summarize_aligned(aligned, split=split, seed=seed, repeats=repeats))
            pool_key = json.dumps([tuple(aligned["meta"][field] for field in GROUP_FIELDS if field != "seed"),
                                   aligned["grader"], aligned["gate_configs"]], sort_keys=True)
            aggregate[pool_key].append((split, aligned))
    if not summaries:
        raise ValueError("No comparison inputs")
    totals = []
    for _, entries in sorted(aggregate.items()):
        for label in ("dev", "confirm", "combined"):
            selected = [g for split, g in entries if label == "combined" or split == label]
            if selected:
                total = summarize_aligned(_pool(selected), split="combined" if label == "combined" else label,
                                          seed=seed, repeats=repeats)
                total["aggregation"] = label + "_total"
                total["sample_count"] = len(selected)
                totals.append(total)
    return {"schema_version": 1, "primary_context": "retrieved", "groups": summaries, "totals": totals,
            "limitations": ["Legacy answers without hashes remain unverified.",
                "NLI also compares maximum contradiction probability; it is not entailment-only.",
                "Development and combined totals do not establish superiority.",
                "Undefined reductions and zero-denominator bootstrap draws are reported as null or excluded.",
                "Totals are separated by dataset, generation model, grading and gate configuration; repeated IDs are clustered."]}


def grader_agreement(left, right, *, split="confirm", seed=13, repeats=BOOTSTRAPS):
    """Agreement is reported per arm; model abstentions are not correctness labels."""
    # Validate shared inputs independently of the deliberately different grading.
    left = [left] if isinstance(left, dict) else list(left)
    right = [right] if isinstance(right, dict) else list(right)
    a, b = align_results(left), align_results(right)
    lm, rm = left[0]["meta"], right[0]["meta"]
    for result in (*left, *right):
        _check_sample(result["meta"], split)
    if (any(lm[f] != rm[f] for f in (*GROUP_FIELDS, "n", "sample_n"))
            or a["ids"] != b["ids"] or a["gate_configs"] != b["gate_configs"]
            or any(lm["prompt_hashes"][arm] != rm["prompt_hashes"][arm] for arm in ("closed", "rag"))):
        raise ValueError("Grader agreement requires the same generated result")
    if lm["grader_model"] == rm["grader_model"]:
        raise ValueError("Grader models must differ")
    ar = {row["id"]: row for row in left[0]["rows"]}
    br = {row["id"]: row for row in right[0]["rows"]}
    def verdicts(results):
        return {(row["id"], gate, unit): record["verdict"] for result in results for row in result["rows"]
                for gate, units in row["gates"].items() for unit, record in units.items()}
    if verdicts(left) != verdicts(right):
        raise ValueError("Gate decisions differ")
    verified = 0
    for identifier in a["ids"]:
        verified += _identity(ar[identifier], br[identifier])
        if ar[identifier]["retrieval_hit"] != br[identifier]["retrieval_hit"]:
            raise ValueError("Retrieval condition mismatch")
        for arm in ("closed", "rag"):
            if ar[identifier][arm]["classification_string"] != br[identifier][arm]["classification_string"]:
                raise ValueError("Original string grades differ")
    agreement = {}
    for arm in ("closed", "rag"):
        pairs = list(zip(a["classes"][arm], b["classes"][arm]))
        if any((x == "model_abstain") != (y == "model_abstain") for x, y in pairs):
            raise ValueError("Generation abstentions differ")
        scored = [(x, y) for x, y in pairs if x != "model_abstain"]
        n = len(scored)
        observed = _ratio(sum(x == y for x, y in scored), n)
        expected = (sum(_ratio(sum(x == c for x, _ in scored), n) *
                        _ratio(sum(y == c for _, y in scored), n) for c in ("correct", "wrong")) if n else None)
        agreement[arm] = {"n": n, "excluded_model_abstain": len(pairs) - n, "agreement": observed,
            "cohen_kappa": (observed - expected) / (1 - expected) if n and expected != 1 else None,
            "correct_to_wrong": sum(x == "correct" and y == "wrong" for x, y in scored),
            "wrong_to_correct": sum(x == "wrong" and y == "correct" for x, y in scored)}
    conclusions = []
    for aligned in (a, b):
        summary = summarize_aligned(aligned, split=split, seed=seed, repeats=repeats)
        conclusions.append([{key: pair[key] for key in ("left", "right", "decision")}
                            for pair in summary["comparisons"] if pair["left"].startswith("derivation/")])
    return {"meta": a["meta"], "sample_group": split,
            "graders": [lm["grader_model"], rm["grader_model"]],
            "identity": {"status": "verified" if verified == len(a["ids"])
                         and a["identity"]["status"] == b["identity"]["status"] == "verified" else "unverified",
                         "verified_questions": min(verified, a["identity"]["verified_questions"],
                                                   b["identity"]["verified_questions"]), "n": len(a["ids"])},
            "arms": agreement, "primary_conclusions": conclusions,
            "primary_conclusion_same": conclusions[0] == conclusions[1] if conclusions[0] else None}


def render_markdown(report):
    def number(value):
        if value is None:
            return "미정의"
        if isinstance(value, list):
            return "[" + ", ".join(number(x) for x in value) + "]"
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    lines = ["같은 답의 관문 비교 (주 조건: retrieved)", ""]
    for section in ("groups", "totals"):
        for group in report.get(section, []):
            meta = group["meta"]
            title = " · ".join(str(meta.get(k, meta.get("seeds"))) for k in ("dataset", "model", "context", "seed"))
            lines += [f"{group.get('aggregation', group['sample_group'])} · {title}",
                      f"생성 답 동일성: {group['identity']['status']} · 채점: {group['grader']['grader_model']}", "",
                      "| 갈래 | 맞음 | 틀림 | 보류 | 응답률 | 응답 중 오답률 | 단독 대비 오답 감소 [95%] | 근거 대비 오답 감소 [95%] | 잃은 정답/거른 오답 | 무작위 잔여 오답 기대 [95%] |",
                      "|---|---:|---:|---:|---:|---:|---|---|---:|---|"]
            for name, arm in group["arms"].items():
                reductions = [number(arm["wrong_reduction"][base]["estimate"]) + " " +
                              number(arm["wrong_reduction"][base]["ci95"]) for base in ("closed", "rag")]
                baseline = arm.get("random_baseline")
                random_text = (number(baseline["expected_remaining_wrong"]) + " " +
                               number(baseline["simulation_interval_95"]) if baseline else "—")
                cells = [name, *(number(arm[k]) for k in ("correct", "wrong", "withheld", "answer_rate", "wrong_rate_delivered")),
                         *reductions, number(arm.get("correct_lost_per_wrong_removed")), random_text]
                lines.append("| " + " | ".join(cells) + " |")
            lines += ["", "| 왼쪽 − 오른쪽 | 잔여 오답 차이 [95%] | 보류 정답 차이 | 판정 |",
                      "|---|---|---:|---|"]
            for pair in group["comparisons"]:
                lines.append(f"| {pair['left']} − {pair['right']} | {pair['remaining_wrong_difference']} "
                             f"{number(pair['ci95'])} | {pair['withheld_correct_difference']} | {pair['decision']} |")
            lines.append("")
    if "grader_agreement" in report:
        value = report["grader_agreement"]
        lines += [f"채점 일치 · {value['sample_group']} · {value['meta']['context']} · 동일성: {value['identity']['status']}", "",
                  "| 갈래 | 채점 수 | 일치율 | Cohen κ | 맞음→틀림 | 틀림→맞음 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm, values in value["arms"].items():
            lines.append("| " + " | ".join([arm] + [number(values[k]) for k in
                ("n", "agreement", "cohen_kappa", "correct_to_wrong", "wrong_to_correct")]) + " |")
        lines += ["", "주 결론 일치: " + number(value["primary_conclusion_same"]), ""]
        for grader, conclusions in zip(value["graders"], value["primary_conclusions"]):
            lines += [f"{grader}", "", "| 관문 쌍 | 판정 |", "|---|---|"]
            lines.extend(f"| {p['left']} − {p['right']} | {p['decision']} |" for p in conclusions)
            lines.append("")
    lines += report.get("limitations", [])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, nargs="+", action="append", default=[])
    parser.add_argument("--confirm", type=Path, nargs="+", action="append", default=[])
    parser.add_argument("--grader-agreement", type=Path, nargs=2)
    parser.add_argument("--grader-left", type=Path, nargs="+", help="Same-sample gate files from one grader")
    parser.add_argument("--grader-right", type=Path, nargs="+", help="Matching gate files from the other grader")
    parser.add_argument("--agreement-split", choices=("dev", "confirm"), default="confirm")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        files = [file for groups in (args.dev, args.confirm) for group in groups for file in group]
        files += args.grader_agreement or []
        files += (args.grader_left or []) + (args.grader_right or [])
        if bool(args.grader_left) != bool(args.grader_right) or (args.grader_agreement and args.grader_left):
            raise ValueError("Use two agreement files or both grader file groups")
        outputs = [args.json_out, args.markdown_out]
        if (len({p.resolve() for p in outputs}) != 2 or any(p.exists() or p.is_symlink() for p in outputs)
                or {p.resolve() for p in outputs}.intersection(p.resolve() for p in files)):
            raise ValueError("Summary outputs must be distinct new files")
        def read(file):
            return json.loads(file.read_text(encoding="utf-8"))
        report = (summarize_compare([read(p) for group in args.dev for p in group],
                                   [read(p) for group in args.confirm for p in group], seed=args.seed)
                  if args.dev or args.confirm else {"schema_version": 1})
        if args.grader_agreement:
            report["grader_agreement"] = grader_agreement(*(read(p) for p in args.grader_agreement),
                split=args.agreement_split, seed=args.seed)
        elif args.grader_left:
            report["grader_agreement"] = grader_agreement([read(p) for p in args.grader_left],
                [read(p) for p in args.grader_right], split=args.agreement_split, seed=args.seed)
        if not args.dev and not args.confirm and not args.grader_agreement and not args.grader_left:
            raise ValueError("Provide comparison or grader agreement inputs")
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        markdown = render_markdown(report)
        for output, content in zip(outputs, (payload, markdown)):
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                stream.write(content)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run offline external benchmarks on exactly the saved sample's ID order."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from hallucination_cure import CureConfig, NLIJudge, __version__ as cure_version
from eval.baselines.core import (Evidence, aggregate_scores, decide, validate_name,
                                 validate_threshold)
from eval.baselines.scorers import MiniCheckScorer, NLIScorer
from eval.external.adapters import DATASETS, load_rows, public_id
from eval.external.cure_source import make_cure, make_llm_cure, merge_verdicts
from eval.external.llm_methods import (CONFIRM_CODES, ERROR_CODES, GUARD_CODES, LLM_METHODS, REASON_CODES,
                                       CountedClient, create_llm_client, cure_diagnostics,
                                       decided_by, endpoint_is_local, llm_run_name,
                                       load_raw_prompt, raw_judge, validate_llm_options)
from eval.external.metrics import calculate_metrics, grade, threshold_sweep
from eval.external.sample import load_sample


def create_scorer(method, model_path, device=None, batch_size=32):
    cls = NLIScorer if method == "nli" else MiniCheckScorer
    return cls(model_path, device=device, batch_size=batch_size)


def evaluate_rows(dataset, *, method, scorer=None, threshold=0.5, cure_factory=make_cure,
                  llm_client=None, judge_guard="strict", judge_confirm=True,
                  judge_mode="consensus", refute_confirm=True, nli_model_path=None,
                  nli_threshold=.5, nli_judge=None):
    if method not in {"cure", "nli", "minicheck"} | LLM_METHODS:
        raise ValueError("Unknown method")
    validate_threshold(threshold)
    if method in LLM_METHODS and llm_client is None:
        raise ValueError("An LLM client is required for LLM methods")
    raw_prompt = load_raw_prompt() if method == "llm-raw" else None
    if method == "cure-llm" and judge_mode == "consensus" and nli_judge is None:
        nli_judge = NLIJudge(nli_model_path, nli_threshold)
    rows = []
    total_calls = error_items = 0
    for number, item in enumerate(dataset, 1):
        start = perf_counter()
        identifier = public_id(item["id"])
        row = {"id": identifier, "expect": item["expect"], "lang": item["lang"],
               "evidence_count": len(item["evidence"])}
        if method in {"cure", "cure-llm"}:
            if method == "cure-llm":
                counted = CountedClient(llm_client)
                cure, timer, judge = make_llm_cure(item, counted, judge_guard=judge_guard,
                                                 judge_confirm=judge_confirm, judge_mode=judge_mode,
                                                 refute_confirm=refute_confirm,
                                                 nli_model_path=nli_model_path, nli_threshold=nli_threshold,
                                                 nli_judge=nli_judge)
            else:
                cure, timer = cure_factory(item)
            setup_end = perf_counter()
            report = cure.check(item["claim"], item["lang"])
            check_end = perf_counter()
            verdicts = [result.verdict.value for result in report.claims]
            actual = merge_verdicts(verdicts)
            row.update(claim_count=len(verdicts), setup_seconds=setup_end - start,
                       check_seconds=check_end - setup_end, index_seconds=timer.index_seconds,
                       scores={"claim_confidences": [float(result.confidence)
                                                      for result in report.claims]})
            if method == "cure-llm":
                row.update(cure_diagnostics(report, judge, counted))
                # An error in any split claim invalidates this item's final decision.
                if row["model_error"]:
                    actual = "UNKNOWN"
                row["decided_by"] = decided_by(report.claims, actual)
        elif method == "llm-raw":
            counted = CountedClient(llm_client)
            actual, diagnostics = raw_judge(item, counted, raw_prompt)
            row.update(diagnostics)
        else:
            if scorer is None:
                raise ValueError("A scorer is required for baseline methods")
            evidence = [Evidence(f"sentence:{i}", item["lang"], text, True)
                        for i, text in enumerate(item["evidence"])]
            pairs = [(entry.text, item["claim"]) for entry in evidence]
            scores = scorer.score(pairs) if pairs else []
            maxima = aggregate_scores(evidence, scores, method)
            actual = (decide(maxima["s_true"], maxima["s_false"], threshold)
                      if evidence else "UNKNOWN")
            keys = ("entail", "neutral", "contra") if method == "nli" else ("support",)
            row["scores"] = {"s_true": maxima["s_true"], "s_false": maxima["s_false"],
                             "pairs": [{key: float(score[key]) for key in keys} for score in scores]}
        row.update(actual=actual, outcome=grade(item["expect"], actual),
                   elapsed_seconds=perf_counter() - start)
        rows.append(row)
        total_calls += row.get("model_calls", 0)
        error_items += int(row.get("model_error", False))
        if number % 100 == 0:
            print(f"processed={number} method={method} model_calls={total_calls} "
                  f"model_error={error_items}", file=sys.stderr, flush=True)
    return rows


def build_result(rows, *, method, dataset, split, sample_file, sample, name=None,
                 threshold=0.5, scorer=None, model_path=None, batch_size=32,
                 data_load_seconds=0.0, scorer_setup_seconds=0.0,
                 llm_model=None, llm_local=None, llm_timeout=60,
                 judge_guard="strict", judge_confirm=True, judge_mode="consensus", refute_confirm=True,
                 nli_model_path=None, nli_threshold=.5):
    baseline = method in {"nli", "minicheck"}
    default_name = (llm_run_name(method, llm_model, judge_guard, judge_confirm, judge_mode, refute_confirm)
                    if method in LLM_METHODS else method)
    name = validate_name(name or default_name)
    public_id(name)
    limitations = [
        "문항별 제공 근거만 참으로 간주한다. 검색 성능이나 실제 세계의 진위를 평가하지 않는다.",
        "언어·데이터셋별 성능이며 서로 다른 데이터셋의 점수를 직접 비교할 수 없다.",
        "95% CI는 문항 단위 iid 부트스트랩이다. 관련 문항의 군집 의존성은 반영하지 않는다.",
        "시간은 워밍업 없는 문항별 생성·판정 시간이며 파일 읽기·모델 초기화·지표 계산은 별도다.",
    ]
    meta = {"method": method, "name": name, "dataset": dataset, "split": split,
            "sample_file": Path(sample_file).name, "n": len(rows), "sample_n": sample["n"],
            "limited": len(rows) < sample["n"], "sample_seed": sample["seed"],
            "source_count": sample["source_count"], "source_files": sample["source_files"],
            "threshold": threshold if baseline else None,
            "device": getattr(scorer, "device", "cpu") if baseline else (
                "cpu" if method == "cure" else None),
            "versions": {"python": platform.python_version(), "hallucination_cure": cure_version,
                         **getattr(scorer, "versions", {})},
            "batch_size": batch_size if baseline else None,
            "data_load_seconds": data_load_seconds,
            "scorer_setup_seconds": scorer_setup_seconds, "limitations": limitations}
    if method in {"cure", "cure-llm"}:
        if method == "cure":
            limitations.append("공개 API의 기본 구조 검증만 사용한다. 신경망 추론·LLM 심판은 사용하지 않는다.")
        limitations.append("문턱 옵션은 Cure에 적용하지 않는다. 구조 confidence는 확률이 아니다.")
        meta.update(claim_count_total=sum(row["claim_count"] for row in rows),
                    claim_count_distribution=dict(sorted(Counter(row["claim_count"] for row in rows).items())),
                    multi_claim_items=sum(row["claim_count"] > 1 for row in rows),
                    zero_claim_items=sum(row["claim_count"] == 0 for row in rows),
                    setup_seconds=sum(row["setup_seconds"] for row in rows),
                    check_seconds=sum(row["check_seconds"] for row in rows),
                    index_seconds=sum(row["index_seconds"] for row in rows),
                    index_timing="StructuralVerifier.rebuild (included in check_seconds)")
    elif baseline:
        meta["model"] = Path(model_path).resolve().name if model_path is not None else "fake"
        limitations.append("모델 확률은 보정하지 않는다. 문장별 최대 점수이며 근거 결합 추론을 하지 않는다.")
        if method == "minicheck":
            limitations.extend(["모든 근거가 참이므로 MiniCheck의 S_F는 항상 0이다. FALSE를 판정할 수 없다.",
                                "MiniCheck는 영어 Flan-T5 기준이며 한국어 성능은 보장하지 않는다.",
                                "기존 채점기의 입력 길이 2048 및 토큰 ID 3·209 규칙을 그대로 쓴다."])
    if method in LLM_METHODS:
        guards = Counter(code for row in rows for code in row["guard_reasons"])
        reasons = Counter(code for row in rows for code in row.get("reason_codes", []))
        errors = Counter()
        for row in rows:
            errors.update(row["model_error_counts"])
        verifier_names = ("structural", "llm_judge", "none") if method == "cure-llm" else ("llm_raw", "none")
        decisions = Counter(row["decided_by"] for row in rows)
        meta.update(model=llm_model, llm_local=llm_local, llm_timeout=llm_timeout,
                    model_calls=sum(row["model_calls"] for row in rows),
                    decisions_by_verifier={key: decisions[key] for key in verifier_names},
                    guard_reason_counts=dict(sorted(guards.items())),
                    reason_counts=dict(sorted(reasons.items())),
                    model_error=sum(row["model_error"] for row in rows),
                    model_error_counts={code: errors[code] for code in sorted(ERROR_CODES)})
        if method == "cure-llm":
            meta.update(judge_mode=judge_mode, refute_confirm=refute_confirm,
                        quote_min_chars=CureConfig().quote_min_chars,
                        judge_guard=judge_guard if judge_mode == "legacy" else None,
                        judge_confirm=judge_confirm if judge_mode == "legacy" else None,
                        retrieval_k=CureConfig().retrieval["k"])
            if judge_mode == "consensus":
                meta.update(nli_model=Path(nli_model_path).name if nli_model_path else "injected",
                            nli_threshold=nli_threshold, consensus_min_judges=CureConfig().consensus_min_judges)
            limitations.append("구조 판정 후 문항별 근거의 앞 최대 5개를 LLM 판정기에 제공한다. 임베딩 재정렬은 사용하지 않는다.")
        else:
            meta["prompt_file"] = "raw_judge.txt"
            limitations.append("모델 단독 판정은 근거 전체와 분할 전 주장을 한 번에 제공하며 빈 근거에서도 1회 호출한다.")
        limitations.extend([
            "로컬 모델 한 종류·표본 일부·프롬프트 한 가지로 얻은 결과는 다른 모델·전체 모집단·프롬프트로 일반화할 수 없다.",
            "모델 오류가 한 번이라도 난 문항은 전체 UNKNOWN으로 처리한다. 오류 메시지와 원시 응답은 저장하지 않는다.",
            "문턱·장치·배치 옵션은 LLM 방법에 적용하지 않는다. 모델 실행 장치는 서버 설정을 따른다.",
        ])
    start = perf_counter()
    result = {"meta": meta, "metrics": calculate_metrics(rows),
              "sweep": threshold_sweep(rows) if baseline else [], "rows": rows}
    meta["metrics_seconds"] = perf_counter() - start
    return result


def validate_result(result):
    """Fail closed on source-text keys, paths, nonfinite values, or stray row fields."""
    allowed = {"id", "expect", "actual", "lang", "outcome", "evidence_count", "claim_count",
               "setup_seconds", "check_seconds", "index_seconds", "elapsed_seconds", "scores",
               "decided_by", "model_calls", "guard_reasons", "reason_codes", "model_error", "model_error_counts"}
    if any(set(row) - allowed for row in result["rows"]):
        raise ValueError("Unexpected result row fields")
    if set(result.get("meta", {}).get("reason_counts", {})) - REASON_CODES:
        raise ValueError("Unexpected diagnostic codes")
    for row in result["rows"]:
        if (set(row.get("guard_reasons", [])) - (GUARD_CODES | CONFIRM_CODES)
                or set(row.get("reason_codes", [])) - REASON_CODES
                or set(row.get("model_error_counts", {})) - ERROR_CODES
                or row.get("decided_by", "none") not in {"structural", "llm_judge", "llm_raw", "none"}):
            raise ValueError("Unexpected diagnostic codes")

    def check(value):
        if isinstance(value, dict):
            if set(value) & {"claim", "evidence", "text", "premise", "hypothesis", "matched_text",
                             "raw", "raw_response", "response", "reasons", "quote", "quote_raw", "api_key", "base_url",
                             "llm_base_url", "llm_api_key"}:
                raise ValueError("Source text fields must not be serialized")
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
        elif isinstance(value, str):
            if "://" in value:
                raise ValueError("Endpoint URLs must not be serialized")
            if (value.startswith(("/", "\\", "~")) or "/Users/" in value or "/home/" in value
                    or (len(value) > 2 and value[1] == ":" and value[2] in "/\\")):
                raise ValueError("Absolute/home paths must not be serialized")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Nonfinite result")
    check(result)


def write_result(result, output):
    validate_result(result)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("cure", "cure-llm", "llm-raw", "nli", "minicheck"))
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--split", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--llm-base-url")
    parser.add_argument("--llm-model")
    parser.add_argument("--llm-timeout", type=float, default=60)
    parser.add_argument("--judge-guard", choices=("strict", "off"), default="strict")
    parser.add_argument("--judge-confirm", choices=("on", "off"), default="on")
    parser.add_argument("--judge-mode", choices=("consensus", "quote", "legacy"), default="consensus")
    parser.add_argument("--nli-model-path", type=Path)
    parser.add_argument("--nli-threshold", type=float, default=.5)
    parser.add_argument("--refute-confirm", choices=("on", "off"), default="on")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "mps"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--name")
    args = parser.parse_args(argv)
    try:
        validate_threshold(args.threshold)
        validate_threshold(args.nli_threshold)
        is_llm = args.method in LLM_METHODS
        baseline = args.method in {"nli", "minicheck"}
        confirm = args.judge_confirm == "on"
        refute_confirm = args.refute_confirm == "on"
        if is_llm:
            validate_llm_options(args.llm_base_url, args.llm_model, args.llm_timeout)
        default_name = (llm_run_name(args.method, args.llm_model, args.judge_guard, confirm,
                                     args.judge_mode, refute_confirm)
                        if is_llm else args.method)
        name = public_id(validate_name(args.name or default_name))
        if args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
            raise ValueError("batch-size and limit must be positive")
        if baseline and (args.model_path is None or not args.model_path.expanduser().is_dir()):
            raise ValueError("nli/minicheck require an existing local --model-path directory")
        if args.method == "cure-llm" and args.judge_mode == "consensus" and (
                args.nli_model_path is None or not args.nli_model_path.expanduser().is_dir()):
            raise ValueError("consensus requires local --nli-model-path and [nli]; "
                             "or explicitly select --judge-mode quote/legacy")
        start = perf_counter()
        sample = load_sample(args.sample, args.data_root, args.dataset, args.split)
        dataset = load_rows(args.data_root, args.dataset, args.split, sample["ids"])
        if args.limit is not None:
            dataset = dataset[:args.limit]
        data_seconds = perf_counter() - start
        start = perf_counter()
        scorer = (create_scorer(args.method, args.model_path, args.device, args.batch_size)
                  if baseline else None)
        llm_client = (create_llm_client(args.llm_base_url, args.llm_model, args.llm_timeout)
                      if is_llm else None)
        nli_judge = (NLIJudge(args.nli_model_path, args.nli_threshold)
                     if args.method == "cure-llm" and args.judge_mode == "consensus" else None)
        setup_seconds = perf_counter() - start if baseline or is_llm else 0.0
        rows = evaluate_rows(dataset, method=args.method, scorer=scorer, threshold=args.threshold,
                             llm_client=llm_client, judge_guard=args.judge_guard, judge_confirm=confirm,
                             judge_mode=args.judge_mode, refute_confirm=refute_confirm,
                             nli_model_path=args.nli_model_path, nli_threshold=args.nli_threshold,
                             nli_judge=nli_judge)
        result = build_result(rows, method=args.method, dataset=args.dataset, split=args.split,
                              sample_file=args.sample, sample=sample, name=name,
                              threshold=args.threshold, scorer=scorer, model_path=args.model_path,
                              batch_size=args.batch_size, data_load_seconds=data_seconds,
                              scorer_setup_seconds=setup_seconds, llm_model=args.llm_model,
                              llm_local=endpoint_is_local(args.llm_base_url) if is_llm else None,
                              llm_timeout=args.llm_timeout, judge_guard=args.judge_guard,
                              judge_confirm=confirm, judge_mode=args.judge_mode,
                              refute_confirm=refute_confirm, nli_model_path=args.nli_model_path,
                              nli_threshold=args.nli_threshold)
        output = args.output or ROOT / "eval/results/external" / f"{name}_{args.dataset}_{args.split}.json"
        write_result(result, output)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    metrics = result["metrics"]
    print(json.dumps({"output": output.name, "n": len(rows), "accuracy": metrics["accuracy"],
                      "outcomes": metrics["outcomes"], "coverage": metrics["coverage"],
                      "risk": metrics["risk"], "total_seconds": metrics["total_seconds"],
                      "index_seconds": result["meta"].get("index_seconds")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

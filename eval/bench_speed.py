"""Deterministic mixed hit/miss throughput; construction time reported separately."""
import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallucination_cure import Claim, Cure, JsonFactSource, StructuralVerifier


def measure(source, texts, lang, queries, rounds):
    verifier = StructuralVerifier()
    sources = (source,)
    claims = [Claim(texts(i), lang) for i in range(queries)]
    started = time.perf_counter()
    verifier.rebuild(sources)
    index_seconds = time.perf_counter() - started
    rates = []
    for _ in range(rounds):
        started = time.perf_counter()
        for claim in claims:
            verifier.verify(claim, sources)
        rates.append(queries / (time.perf_counter() - started))
    cure = Cure(sources, verifiers=[verifier], languages=verifier.languages)
    started = time.perf_counter()
    for claim in claims:
        cure.check(claim.text, lang=lang)
    pipeline_rate = queries / (time.perf_counter() - started)
    return {"entries": sum(1 for _ in source.entries()), "queries_per_round": queries,
            "rounds": rounds, "structural_index_seconds": index_seconds,
            "structural_rates": rates, "structural_median_per_second": statistics.median(rates),
            "pipeline_per_second": pipeline_rate}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", default=str(ROOT / "knowledge/base"))
    parser.add_argument("--size", type=int, default=20000)
    parser.add_argument("--queries", type=int, default=20000)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "eval/results/speed.json")
    args = parser.parse_args(argv)
    if min(args.size, args.queries, args.rounds) <= 0:
        parser.error("size, queries and rounds must be positive")
    base_texts = ["불은 뜨겁다", "불은 차갑다", "물은 뜨겁다", "불은 안 뜨겁다"]
    started = time.perf_counter()
    base = JsonFactSource(args.kb)
    base_seconds = time.perf_counter() - started
    result = {"measured_at": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "platform": platform.platform(), "machine": platform.machine(),
              "policy": "in-memory warm structural index; no model, network or result cache; source load excluded",
              "base": measure(base, lambda i: base_texts[i % len(base_texts)], "ko", args.queries, args.rounds)}
    result["base"]["source_load_seconds"] = base_seconds
    with TemporaryDirectory(prefix="synthetic-", dir=ROOT / "eval") as temporary:
        path = Path(temporary) / "facts.json"
        facts = [{"id": "synthetic_%d" % i, "statement": {"en": "Object%d is stable" % i}} for i in range(args.size)]
        path.write_text(json.dumps({"data": facts}), encoding="utf-8")
        started = time.perf_counter()
        source = JsonFactSource(path)
        load_seconds = time.perf_counter() - started
        def text(i):
            # Rotate through distinct subjects; half exact hits, quarter polarity
            # reversals, quarter absent subjects. No repeated-input cache.
            subject = i % args.size
            if i % 4 == 3:
                subject += args.size
            return "Object%d is %sstable" % (subject, "not " if i % 4 == 2 else "")
        result["synthetic"] = measure(source, text, "en", args.queries, args.rounds)
        result["synthetic"]["source_load_seconds"] = load_seconds
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create deterministic simple random samples without replacement, offline."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from eval.external.adapters import DATASETS, QA_DATASETS, iter_rows, public_id, source_checksums
from eval.external import rag_adapters


def _checksums(data_root, dataset, split):
    if dataset not in rag_adapters.RAG_DATASETS:
        return source_checksums(data_root, dataset, split)
    import hashlib
    root = Path(data_root)
    result = []
    for file in rag_adapters.dataset_files(root, dataset, split):
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result.append({"file": file.relative_to(root).as_posix(), "sha256": digest.hexdigest()})
    return result


def make_sample(data_root, dataset, split, *, seed=13, n=2000):
    if n <= 0:
        raise ValueError("n must be positive")
    population, labels = [], {}
    reader = rag_adapters.iter_rows if dataset in rag_adapters.RAG_DATASETS else iter_rows
    for row in reader(data_root, dataset, split):
        population.append(row["id"])
        labels[row["id"]] = ("unlabeled" if dataset in QA_DATASETS else
                             str(row["answer_hallucinated"]).lower()
                             if dataset in rag_adapters.RAG_DATASETS else row["expect"])
    if n > len(population):
        raise ValueError("n exceeds the source population")
    ids = random.Random(seed).sample(population, n)
    return {"schema_version": 1, "dataset": dataset, "split": split, "seed": seed,
            "n": n, "source_count": len(population), "ids": ids,
            "source_label_distribution": dict(sorted(Counter(labels.values()).items())),
            "label_distribution": dict(sorted(Counter(labels[i] for i in ids).items())),
            "source_files": _checksums(data_root, dataset, split)}


def load_sample(file, data_root, dataset, split):
    sample = json.loads(Path(file).read_text(encoding="utf-8"))
    if (sample.get("schema_version") != 1 or sample.get("dataset") != dataset
            or sample.get("split") != split):
        raise ValueError("Sample schema/dataset/split mismatch")
    ids = sample.get("ids")
    if not isinstance(ids, list) or not ids or sample.get("n") != len(ids):
        raise ValueError("Invalid sample ID list/count")
    ids = [public_id(value) for value in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample ID")
    if sample.get("source_files") != _checksums(data_root, dataset, split):
        raise ValueError("Source files/checksums differ from the saved sample")
    return sample


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=tuple(DATASETS) + tuple(rag_adapters.RAG_DATASETS) + tuple(QA_DATASETS))
    parser.add_argument("--split", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        sample = make_sample(args.data_root, args.dataset, args.split, seed=args.seed, n=args.n)
        output = args.output or ROOT / "eval/external/samples" / (
            f"{args.dataset}_{args.split}_seed{args.seed}_n{args.n}.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(sample, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"sample={output.name} n={sample['n']} source_count={sample['source_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Check exported SPECIAL training records and recompute Table 1 metrics offline."""

import argparse
import hashlib
import json
import math
import random
import statistics
from fractions import Fraction
from pathlib import Path

from reproduction.special_pacs import DOMAINS, SEEDS, SHA, metrics, partition

SIZES = (3929, 2344, 1670, 2048)
TEST = (786, 469, 333, 410)
PAPER = (45.29, -11.66)


def check(row, expected=None):
    seed = row["seed"]
    rng = random.Random(seed)
    if row["sha256"] != SHA or seed not in SEEDS:
        raise ValueError("Unrecognized data or seed")
    updates = 0
    examples = 0
    for i, (task, domain, size, test) in enumerate(
        zip(row["tasks"], DOMAINS, SIZES, TEST, strict=True)
    ):
        sizes = task["train_sizes"]
        if (
            task["domain"] != domain
            or len(sizes) != 8
            or min(sizes) <= 0
            or sum(sizes) + test != size
            or task["test_size"] != test
        ):
            raise ValueError("Unexpected partition")
        if expected is not None:
            blocks, heldout = expected[i]
            h = hashlib.sha256(json.dumps([blocks, heldout]).encode()).hexdigest()
            if h != task["partition_sha256"] or sizes != list(map(len, blocks)):
                raise ValueError("Split reconstruction failed")
        if task["selected"] != [rng.sample(range(8), 4) for _ in range(30)]:
            raise ValueError("Unexpected schedule")
        for clients in task["selected"]:
            updates += len(clients)
            examples += sum(sizes[k] for k in clients) * 5
    counts = row["counts"]
    computed = metrics(counts)
    for result in counts:
        for j, (hits, n) in enumerate(result):
            if type(hits) is not int or n != TEST[j]:
                raise ValueError("Invalid observation")
    # Independently aggregate correct-count differences with exact rational arithmetic.
    acc = sum(Fraction(h, n) for h, n in counts[-1]) * 25
    bwt = (
        sum(Fraction(counts[-1][j][0] - counts[j][j][0], TEST[j]) for j in range(3))
        * 100
        / 3
    )
    for exact, a, b in zip((acc, bwt), computed, row["acc_bwt"], strict=True):
        if max(
            abs(float(exact) - a), abs(float(exact) - b)
        ) > 1e-9 or not math.isfinite(b):
            raise ValueError("Saved metric mismatch")
    return dict(
        seed=seed,
        client_updates=updates,
        examples=examples,
        acc=float(acc),
        bwt=float(bwt),
    )


def summarize(rows, parquet=None):
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("Expected all three seeds in paper order")
    splits = {}
    if parquet:
        import numpy as np
        import pyarrow.parquet as pq

        with parquet.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("Unverified PACS file")
        table = pq.read_table(parquet, columns=["label", "domain"])
        labels = np.asarray(table["label"])
        domains = np.array(
            [s.lower().replace(" ", "_") for s in table["domain"].to_pylist()]
        )
        splits = {s: list(partition(labels, domains, s)) for s in SEEDS}
    values = [check(r, splits.get(r["seed"])) for r in rows]
    result = {"runs": values}
    for name, target in zip(("acc", "bwt"), PAPER, strict=True):
        scores = [v[name] for v in values]
        mean = statistics.mean(scores)
        result[name] = dict(
            mean=mean, sd=statistics.stdev(scores), target=target, gap=mean - target
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Optional original PACS Parquet to verify all splits"
    )
    parser.add_argument(
        "--records", type=Path, default=Path(__file__).with_name("special_pacs.json")
    )
    args = parser.parse_args()
    records = json.loads(args.records.read_bytes())
    print(json.dumps(summarize(records, args.data), indent=2))

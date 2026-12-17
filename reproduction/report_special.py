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
TABLE_11 = (37.61, 42.55, 52.53, 48.48)


def check_observations(observations):
    """Check only printed counts. Never infer unseen rounds or seed results."""
    outputs = []
    for seed, row in zip(SEEDS, observations, strict=True):
        counts = row["counts"]
        if row["seed"] != seed or not 1 <= len(counts) <= 4:
            raise ValueError("Unexpected seed or observation count")
        for i, stage in enumerate(counts):
            if len(stage) != i + 1:
                raise ValueError("Missing domain")
            for j, (hits, n) in enumerate(stage):
                if type(hits) is not int or not 0 <= hits <= n or n != TEST[j]:
                    raise ValueError("Invalid test counts")
        output = dict(seed=seed, observed_tasks=len(counts))
        if len(counts) == 4:
            acc, bwt = check_metrics(row)
            first = statistics.mean(100 * counts[i][i][0] / TEST[i] for i in range(3))
            output.update(acc=acc, bwt=bwt, first_three_at_acquisition=first)
        elif "acc_bwt" in row:
            raise ValueError("Incomplete seed with a final score")
        outputs.append(output)
    return outputs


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
    acc, bwt = check_metrics(row)
    return dict(seed=seed, client_updates=updates, examples=examples, acc=acc, bwt=bwt)


def check_metrics(row):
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
    return float(acc), float(bwt)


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
    # Eq. 10 expresses BWT as mean final minus mean initial on domains 1-3.
    # Keep the fourth domain out of both means.
    domains = {}
    for j, name in enumerate(DOMAINS):
        first = statistics.mean(100 * r["counts"][j][j][0] / TEST[j] for r in rows)
        final = statistics.mean(100 * r["counts"][-1][j][0] / TEST[j] for r in rows)
        domains[name] = dict(
            first=first, final=final, target=TABLE_11[j], gap=final - TABLE_11[j]
        )
    result["domains"] = domains
    initial = statistics.mean(domains[k]["first"] for k in DOMAINS[:-1])
    paper_initial = statistics.mean(TABLE_11[:-1]) - PAPER[1]
    result["first_three_at_acquisition"] = dict(
        mean=initial, implied_paper=paper_initial, gap=initial - paper_initial
    )
    early_final = statistics.mean(domains[k]["final"] for k in DOMAINS[:-1])
    if not math.isclose(early_final - initial, result["bwt"]["mean"], abs_tol=1e-9):
        raise ValueError("BWT disagrees with the domain means")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Optional original PACS Parquet to verify all splits"
    )
    parser.add_argument(
        "--records", type=Path, help="Combined full GPU exports, in seed order"
    )
    args = parser.parse_args()
    events = json.loads(Path(__file__).with_name("special_log.json").read_bytes())[
        "observations"
    ]
    checked = check_observations(events)
    if args.records:
        records = json.loads(args.records.read_bytes())
        for event, record in zip(events, records, strict=True):
            if record["counts"][: len(event["counts"])] != event["counts"]:
                raise ValueError("Export disagrees with live event counts")
        print(json.dumps(summarize(records, args.data), indent=2))
    elif args.data:
        parser.error("--data requires full --records with partition hashes")
    else:
        print(json.dumps(checked, indent=2))

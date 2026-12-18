"""Verify full seed-0 CA²FL traces and recompute the paper window from counts."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, pstdev, stdev

from reproduction.ca2fl.ca2fl import schedule

HERE = Path(__file__).parent
PAPER = {0.1: 59.50, 0.01: 37.30}


def summarize(run, reference, initial):
    meta, trace = run["summary"], run["trace"]
    for field in (
        "alpha",
        "seed",
        "rounds",
        "assignments_sha256",
        "events_sha256",
        "train_rows",
        "example_visits",
        "updates",
        "cache_reuses",
        "clients_seen",
    ):
        if meta[field] != reference[field]:
            raise ValueError(f"Mismatch for {field}")
    if meta["model"] != "resnet18" or meta["test_images"] != 10000:
        raise ValueError("Expected the full ResNet-18 evaluation")
    alpha = meta["alpha"]
    if len(trace) != 500 or meta["rounds"] != 500 or meta["seed"] != 0:
        raise ValueError("Require a complete seed-0 trace")
    if (
        trace[0]["norm"] != initial["update_norm"]
        or trace[0]["images"] != initial["images"]
    ):
        raise ValueError("Inconsistent first server update")
    expected = json.loads(json.dumps(list(schedule(0, 500))))
    counts = []
    for i, (row, events) in enumerate(zip(trace, expected, strict=True), 1):
        if row["round"] != i or row["events"] != events:
            raise ValueError(f"Unexpected client or pull version at round {i}")
        if not math.isfinite(row["norm"]) or row["norm"] < 0:
            raise ValueError(f"Invalid update norm at round {i}")
        if i <= 495:
            if "correct" in row:
                raise ValueError("Test evaluation before round 496")
        else:
            value = row.get("correct")
            if type(value) is not int or not 0 <= value <= 10000:
                raise ValueError(f"Invalid top-1 count at round {i}")
            counts.append(value)
    if sum(row["images"] for row in trace) != reference["example_visits"]:
        raise ValueError("Inconsistent training work")
    scores = [v / 100 for v in counts]
    metrics = {
        "last_five_top1_percent": mean(scores),
        "last_five_sample_sd_pp": stdev(scores),
        "last_five_population_sd_pp": pstdev(scores),
    }
    for key, value in metrics.items():
        if not math.isclose(value, meta[key], abs_tol=1e-10, rel_tol=0):
            raise ValueError(f"Incorrect reported statistic {key}")
    return {
        "alpha": alpha,
        "correct_counts_496_to_500": counts,
        **metrics,
        "paper_percent": PAPER[alpha],
        "gap_pp": round(mean(scores) - PAPER[alpha], 6),
        "segments": meta["segments"],
        "paper_match_certified": False,
    }


def read(path):
    data = path.read_bytes()
    run = json.loads(data)
    alpha = run["summary"]["alpha"]
    idx = list(PAPER).index(alpha)
    reference = json.loads((HERE / "ca2fl_checks.json").read_bytes())[idx]["pooled"]
    initial = json.loads((HERE / "ca2fl_round1.json").read_bytes())[idx]
    return {
        **summarize(run, reference, initial),
        "trace_file_sha256": hashlib.sha256(data).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([read(p) for p in args.files], allow_nan=False, indent=2))

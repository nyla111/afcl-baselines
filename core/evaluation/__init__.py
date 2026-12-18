"""Read native outputs. Do not pool incompatible accuracy conventions."""

import csv
import hashlib
import json
import math

from baselines.nccl import HASH, REV
from core.scheduler import audit_events, require


def inspect_run(path, entries):
    origin = json.loads((path / "origin.json").read_text())
    require(
        origin["returncode"] == 0
        and origin["revision"] == REV
        and origin["archive_sha256"] == HASH,
        "Wrong upstream or failed command",
    )
    row = entries[origin["id"]]
    data = json.loads((path / "run.json").read_text())
    config = data["config"]
    require(
        data["method"] == row["nccl_id"] and data["protocol"] == row["protocol"],
        "Method or protocol mismatch",
    )
    require(
        data["profile"] == "smoke"
        and config["dataset"] == "synthetic"
        and config["gpu"] == -1,
        "Expected synthetic CPU run",
    )
    require(
        config["seed"]
        == int(origin["arguments"][origin["arguments"].index("--seed") + 1]),
        "Seed mismatch",
    )
    for flag, val in zip(row.get("args", [])[::2], row.get("args", [])[1::2]):
        require(str(config[flag[2:]]) == val, "Ineffective override")
    if row["id"] == "fedavg-replay":
        require(config["memory_size"] > 0, "Missing replay budget")
    for file in ("model.pt", "metrics.csv"):
        require((path / file).stat().st_size > 0, f"Empty {file}")
    with (path / "metrics.csv").open(newline="") as f:
        metrics = list(csv.DictReader(f))
    require(bool(metrics), "No evaluations")
    for record in metrics:
        require(
            all(math.isfinite(float(v)) for v in record.values() if v),
            "Nonfinite metrics",
        )
    require(
        all(int(a["round"]) < int(b["round"]) for a, b in zip(metrics, metrics[1:])),
        "Round ordering",
    )
    async_eval = data["protocol"].startswith("asynchronous-")
    metric, limit = ("AC", 100) if async_eval else ("test_accuracy", 1)
    require(
        all(0 <= float(m[metric]) <= limit for m in metrics), "Invalid accuracy scale"
    )
    output = dict(
        id=row["id"],
        protocol=row["protocol"],
        seed=config["seed"],
        stage="smoke",
        rows=len(metrics),
        metric=metric,
        unit="percent" if async_eval else "fraction",
        metrics_sha256=hashlib.sha256((path / "metrics.csv").read_bytes()).hexdigest(),
        paper_reproduced=False,
    )
    if row["nccl_id"] == "c2afcl":
        coverage = json.loads((path / "data_coverage.json").read_text())
        events = [
            json.loads(line)
            for line in (path / "events.jsonl").read_text().splitlines()
        ]
        output["trace"] = audit_events(
            events, config, coverage, int(metrics[-1]["version"])
        )
    return output

"""Run each registered smoke configuration. Preserve a fresh, auditable directory."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from afcl.__main__ import registry
from baselines.nccl import prepare, run
from core.evaluation import inspect_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", default=1, type=int, choices=range(1, 5))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists, select a new directory.")
    entries = registry()
    prepare()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [(name, 0) for name, row in sorted(entries.items()) if row.get("nccl_id")]
    tasks.extend([("c2afcl", 1), ("c2afcl-stress", 1)])

    def do(job):
        name, seed = job
        folder = args.output / name / str(seed)
        run(entries[name], seed, folder)
        result = inspect_run(folder, entries)
        print(f"{name} seed {seed} passed", flush=True)
        return result

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(do, tasks))
    (args.output / "checks.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

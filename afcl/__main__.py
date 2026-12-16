"""A small registry and CLI for reproducible baseline checks."""

import argparse
import json
from pathlib import Path

from baselines import nccl
from core.evaluation import inspect_run


def registry():
    rows = json.loads((nccl.ROOT / "baselines/registry.json").read_text())
    result = {r["id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate baseline id")
    return result


def main():
    rows = registry()
    parser = argparse.ArgumentParser(prog="python -m afcl")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    c = sub.add_parser("catalog")
    c.add_argument("id", choices=list(rows))
    p = sub.add_parser("prepare")
    p.add_argument("--archive", type=Path)
    run = sub.add_parser("run")
    run.add_argument("id", choices=[k for k, r in rows.items() if r.get("nccl_id")])
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--output", type=Path)
    check = sub.add_parser("check")
    check.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.cmd == "list":
            for k, r in rows.items():
                mode = "smoke" if r.get("nccl_id") else "catalog"
                print(f"{k:17} {mode:9} {r['protocol']:28} {r['role']}")
        elif args.cmd == "catalog":
            print(json.dumps(rows[args.id], indent=2, ensure_ascii=False))
        elif args.cmd == "prepare":
            print(nccl.prepare(args.archive))
        else:
            if args.cmd == "run":
                if not 0 <= args.seed < 2**32:
                    parser.error("seed must fit uint32")
                dest = args.output or Path("results") / args.id / str(args.seed)
                nccl.run(rows[args.id], args.seed, dest)
                paths = [dest]
            else:
                paths = args.paths
            print(json.dumps([inspect_run(d, rows) for d in paths], indent=2))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

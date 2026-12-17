"""Offline checks on paper rows, released code, and the RC-FCL data protocol.

Run as a module in a fresh process. See REMAINING.md for source locations.
"""

import argparse
import ast
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import zipfile
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from baselines import nccl

ROOT = Path(".working")
VERSIONS = {
    "target": "78cb9c05eea2555c33c0b83391811c3bb1ef059c",
    "fedweit": "83c0bcd10b4934abe3af3a9b6d2e5b77566b9567",
    "fedcbdr": "33b27549950a6c2a3962a4ea2f0ad92ee8743ec0",
}
SUPPLEMENT = "4699cd333a8642f2cb1e11c8ea16d5c900b6c2b108054e77663ea57969794718"


def source(key, path):
    return subprocess.check_output(
        ["git", "-C", str(ROOT / f"rel_{key}"), "show", VERSIONS[key] + ":" + path]
    )


def table_checks():
    # Selected printed rows only, no author run histories.
    rows = {
        "glfc_cifar100": ("90.0 82.3 77.0 72.3 65.0 66.3 59.7 56.3 50.3 50.0", "66.9"),
        "glfc_without_cgc": (
            "89.0 80.0 75.0 70.0 63.3 62.0 57.0 54.7 50.3 46.0",
            "60.1",
        ),
        "glfc_imagenet_subset": (
            "73.0 69.3 68.0 61.0 58.3 54.0 51.3 48.0 44.3 42.7",
            "57.0",
        ),
        "glfc_tiny_first_ten": (
            "68.7 63.3 61.7 57.3 56.0 53.0 50.3 47.7 46.3 45.0",
            "54.9",
        ),
        "special_vlcs": ("0.7056 0.5385 0.4813 0.4715", "0.5492"),
        "pfeddil_digit": ("92.82 90.39 87.14 86.75", "89.28"),
        "pfeddil_office": ("46.53 43.87 48.12", "46.17"),
        "pfeddil_domainnet": ("48.43 47.19 52.48 54.07 50.36 57.61", "51.69"),
    }
    out = {}
    for key, (values, printed) in rows.items():
        nums = list(map(Decimal, values.split()))
        mean = sum(nums) / len(nums)
        diff = mean - Decimal(printed)
        # Each input and the printed average can be rounded by half a unit.
        unit = Decimal(1).scaleb(Decimal(printed).as_tuple().exponent)
        out[key] = {
            "mean": round(float(mean), 7),
            "printed": float(printed),
            "outside_rounding": abs(diff) > unit,
        }
    return out


def fedcbdr():
    data = (ROOT / "fedcbdr.zip").read_bytes()
    assert hashlib.sha256(data).hexdigest() == SUPPLEMENT
    with zipfile.ZipFile(ROOT / "fedcbdr.zip") as z:
        program = z.read("main.py")
        assert program == source("fedcbdr", "main.py")
        methods = [
            node.module.replace(".", "/") + ".py"
            for node in ast.parse(program).body
            if isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith("methods.")
        ]
        missing = sorted(set(methods) - set(z.namelist()))
        tree = (
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(ROOT / "rel_fedcbdr"),
                    "ls-tree",
                    "-r",
                    "--name-only",
                    VERSIONS["fedcbdr"],
                ]
            )
            .decode()
            .splitlines()
        )
        assert missing == sorted(set(methods) - set(tree))
        return {"mandatory_imports": len(methods), "missing_in_both": missing}


def fedweit():
    nets = ast.parse(source("fedweit", "modules/nets.py"))
    shape_list = next(
        ast.literal_eval(n.value)
        for n in ast.walk(nets)
        if isinstance(n, ast.Assign)
        and ast.unparse(n.targets[0]) == "self.shapes"
        and isinstance(n.value, ast.List)
    )
    assert b"args.client_sparsity = 0.3" in source("fedweit", "config.py")
    code = source("fedweit", "modules/federated.py")
    assert b"math.floor(len(m_sorted)*(self.args.client_sparsity))" in code
    assert b"tf.greater(tf.abs(mask), thres)" in code
    total = kept = 0
    for shape in shape_list:
        mask = np.arange(1, shape[-1] + 1)
        threshold = np.sort(mask)[math.floor(len(mask) * 0.3)]
        kept += int((mask > threshold).sum()) * math.prod(shape[:-1])
        total += math.prod(shape)
    return {
        "dense": total,
        "retained_distinct_masks": kept,
        "fraction": kept / total,
        "dense_weight_gb_per_task": total * 4 * 5 * 20 / 1e9,
        "retained_weight_gb_per_task": kept * 4 * 5 * 20 / 1e9,
    }


def target():
    module = source("target", "methods/target.py")
    assert b"from models.base import BaseLearner" in module
    assert b"zip((train_data_loader), (self.syn_data_loader))" in module
    # Replay only the inspected NumPy partitioner on a balanced task's labels.
    data = source("target", "utils/data_manager.py")
    assert (
        hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        == "7f99a483b34197478510c8fdee38e3d0b8e693e0"
    )
    fn = next(
        n for n in ast.parse(data).body if getattr(n, "name", None) == "partition_data"
    )
    env = {"np": np}
    exec(compile(ast.Module([fn], type_ignores=[]), "partition_data", "exec"), env)  # noqa: S102
    result = []
    for tasks in (5, 10):
        count = 50000 // tasks
        iters = math.ceil(count / (5 * 128))
        syn_bs = 8000 // iters
        cap = math.ceil(8000 / syn_bs) * 128
        for beta in (0, 1, 0.5):
            lost = []
            for seed in range(20):
                np.random.seed(seed)
                clients = env["partition_data"](
                    np.repeat(np.arange(100 // tasks), 500), beta=beta, n_parties=5
                )
                sizes = [len(v) for v in clients.values()]
                assert sum(sizes) == count
                lost.append(sum(max(0, n - cap) for n in sizes))
            result.append(
                {
                    "tasks": tasks,
                    "beta": beta,
                    "max_real_per_client": cap,
                    "affected_partitions": sum(n > 0 for n in lost),
                    "mean_rows_omitted": sum(lost) / len(lost),
                    "max_rows_omitted": max(lost),
                }
            )
    return result


def rc_stream(path):
    with tempfile.TemporaryDirectory() as d:
        nccl.unpack(nccl.CACHE, Path(d))
        sys.path.insert(0, d)
        try:
            from nccl_benchmark.protocols.rcfcl_data import load_rcfcl_data

            rows = []
            for alpha in (None, 0.5, 0.1):
                args = SimpleNamespace(
                    dataset="cifar100",
                    data_dir=str(path),
                    num_tasks=10,
                    seed=0,
                    comm_round=100,
                    client_num_in_total=20,
                    rc_iid=alpha is None,
                    alpha=alpha or 0.5,
                )
                data = load_rcfcl_data(args)
                labels = np.array(data.train_dataset.targets)
                all_ids = []
                sizes = []
                shifted = []
                for stage in range(10):
                    by_client = data.stage_indices[stage]
                    by_label = 0
                    for client, ids in by_client.items():
                        all_ids.extend(ids)
                        sizes.append(len(ids))
                        applied = data._transforms_for(client, stage, 99)
                        by_label += sum(int(labels[i]) in applied for i in ids)
                    shifted.append(by_label)
                assert sorted(all_ids) == list(range(50000))
                rows.append(
                    {
                        "alpha": alpha,
                        "clients_with_event": sum(
                            len(e["clients"]) for e in data.events
                        ),
                        "min_client_stage": min(sizes),
                        "max_client_stage": max(sizes),
                        "empty_client_stages": sizes.count(0),
                        "end_stage_transformed_rows": shifted,
                        "total_transformed_rows": sum(shifted),
                    }
                )
                del data
            return rows
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "cifar100")
    options = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    results = {
        "table_arithmetic": table_checks(),
        "fedcbdr": fedcbdr(),
        "fedweit": fedweit(),
        "target": target(),
        "rc_fcl": rc_stream(options.data),
    }
    report = Path(__file__).with_suffix(".json")
    print(json.dumps(results, indent=2))
    if report.exists():
        assert results == json.loads(report.read_bytes())
    else:
        with report.open("x", encoding="utf8", newline="\n") as f:
            json.dump(results, f, indent=2, allow_nan=False)
            f.write("\n")

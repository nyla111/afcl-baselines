"""Build a private GLFC release check from the reviewed upstream Git tree."""

import argparse
import json
import subprocess
from pathlib import Path

from reproduction.ca2fl.build_ca2fl_notebook import cell

REV = "11e161a9d57ecd14126201b7bd9a424137749ee5"
TREE = "a1b704432a4335ddc1cd3748a91a8e74e818dd47"


def sources(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    if git("rev-parse", REV + ":src").decode().strip() != TREE:
        raise ValueError("Unexpected GLFC source tree")
    files = git("ls-tree", "--name-only", TREE).decode().splitlines()
    return {n: git("show", TREE + ":" + n).decode() for n in files if n.endswith(".py")}


# This standalone child process stops after a single local update. No file is edited.
PROBE = """
import json
import runpy

from GLFC import GLFC_model
from iCIFAR100 import iCIFAR100

iCIFAR100.__len__ = lambda self: len(self.TrainData)
iCIFAR100.__getitem__ = iCIFAR100.getTrainItem
train = GLFC_model.train

def observe(self, *args):
    counts = []
    original = self._compute_loss
    def record(index, images, labels):
        loss = original(index, images, labels)
        counts.append((len(labels), loss.detach()))
        return loss
    self._compute_loss = record
    train(self, *args)
    import torch
    print("CLIENT", json.dumps(dict(
        classes=self.current_class, epochs=self.epochs, batches=len(counts),
        samples=sum(c for c,_ in counts), device=str(counts[0][1].device),
        finite=bool(torch.stack([v for _,v in counts]).isfinite().all())
    )), flush=True)
    raise SystemExit(0)

GLFC_model.train = observe
runpy.run_path("fl_main.py",run_name="__main__")
"""

RUN = r"""
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import torchvision

if not torch.cuda.is_available():
    raise RuntimeError("GPU required. No training started.")
root = Path(tempfile.mkdtemp())
for name, content in files.items():
    (root/name).write_bytes(content.encode())
(root/"client_check.py").write_text(probe)
report = dict(revision=revision, python=platform.python_version(),
    numpy=np.__version__, torch=torch.__version__, torchvision=torchvision.__version__,
    gpu=torch.cuda.get_device_name(0), native=[])
print("GLFC_ENV", json.dumps(report), flush=True)
data = torchvision.datasets.CIFAR100(root/"dataset", train=True, download=True)
assert len(data)==50000
print("GLFC_DATA", len(data), flush=True)
del data

def launch(script, seed):
    p = subprocess.run([sys.executable, "-u", script, "--seed", str(seed)],
        cwd=root, capture_output=True, timeout=480, text=True)
    lines = p.stdout.splitlines()
    for line in lines:
        if line.startswith("CLIENT "):
            assert p.returncode==0
            return json.loads(line[7:])
    info = dict(seed=seed, exit=p.returncode,
        rounds=sum("classification accuracy of global model" in l for l in lines),
        error=p.stderr.strip().splitlines()[-1][:180] if p.stderr.strip() else "",
        loader='iCIFAR100.py"' in p.stderr and 'in __len__' in p.stderr)
    if 'select part of clients to conduct local training' in lines:
        info["clients"]=json.loads(lines[lines.index('select part of clients to conduct local training')+1])
    if not info["loader"]:
        print(p.stderr[-1200:], flush=True)
    return info

for seed in (2021,2022,2023):
    entry=launch("fl_main.py",seed)
    report["native"].append(entry)
    print("GLFC_NATIVE",json.dumps(entry),flush=True)
    Path("glfc.json").write_text(json.dumps(report))
if all(row["loader"] and "broadcast" in row["error"] for row in report["native"]):
    report["diagnostic_2021"]=launch("client_check.py",2021)
    print("GLFC_CLIENT", json.dumps(report["diagnostic_2021"]),flush=True)
    Path("glfc.json").write_text(json.dumps(report))
"""


def build(repo):
    compile(PROBE, "client_check.py", "exec")
    bundle = f"revision={REV!r}\nprobe={PROBE!r}\nfiles={sources(repo)!r}\n"
    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "language": "python",
                "display_name": "Python 3",
            }
        },
        "cells": [
            cell(
                "markdown",
                "# GLFC CIFAR-100 release check\nPrivate diagnostic of conditionWang/FCIL. Three native launches capped at eight minutes each. On a confirmed array comparison failure, run one isolated training client. No benchmark scores.",
            ),
            cell("code", bundle),
            cell("code", RUN),
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(".working/rel_glfc"))
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8") as dest:
        json.dump(build(args.repo), dest)

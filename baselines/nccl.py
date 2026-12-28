"""Run the original NCCL Python package from a hash-checked, pinned ZIP."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

REV = "6788abc122f801d9eb4939e0de0717e95ab43040"
HASH = "235d63480637c6e0aa4af14b2da0a8eeaff77708ece6cb2585c592cf44e94be8"
URL = f"https://raw.githubusercontent.com/YichenLi-Hust/NCCL/{REV}/NCCL_Benchmark.zip"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".working" / REV / "NCCL_Benchmark.zip"


def check(path):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASH:
            raise ValueError(f"Unexpected archive checksum at {path}")


def prepare(local=None):
    if CACHE.exists():
        check(CACHE)
        return CACHE
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE.parent) as work:
        temp = Path(work) / "download.zip"
        source = open(local, "rb") if local else urlopen(URL, timeout=120)
        with source as f, temp.open("wb") as sink:
            shutil.copyfileobj(f, sink)
        check(temp)
        temp.replace(CACHE)
    return CACHE


def unpack(archive, root):
    check(archive)
    # The upstream zip uses a case-sensitive folder name that differs from its imports.
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            path = PurePosixPath(name)
            if not name.startswith("NCCL_Benchmark/") or path.suffix != ".py":
                continue
            if ".." in path.parts or "\\" in name:
                raise ValueError("Unexpected archive member")
            dest = root / "nccl_benchmark" / Path(*path.parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)


def run(entry, seed, output):
    if not entry.get("nccl_id"):
        raise ValueError("Catalog-only entry. No runner registered.")
    if not CACHE.is_file():
        raise ValueError("Run 'python -m afcl prepare' first.")
    if output.exists():
        raise ValueError("Output already exists. Choose a fresh directory.")
    args = [
        "-m",
        "nccl_benchmark",
        "run",
        entry["nccl_id"],
        "--profile",
        "smoke",
        "--seed",
        str(seed),
        "--gpu",
        "-1",
        "--output-dir",
        str(output.resolve()),
        *entry.get("args", []),
    ]
    with tempfile.TemporaryDirectory() as work:
        unpack(CACHE, Path(work))
        env = os.environ.copy()
        env.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            WANDB_MODE="disabled",
            PYTHONDONTWRITEBYTECODE="1",
        )
        # Reserve the output atomically. The upstream runner requires an empty directory.
        output.mkdir(parents=True, exist_ok=False)
        result = subprocess.run(
            [sys.executable, *args],
            env=env,
            cwd=work,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (output / "stdout.log").write_text(result.stdout)
        evidence = dict(
            id=entry["id"],
            source=URL,
            revision=REV,
            archive_sha256=HASH,
            arguments=args,
            returncode=result.returncode,
            stage="smoke",
            paper_reproduced=False,
        )
        (output / "origin.json").write_text(json.dumps(evidence, indent=2) + "\n")
        if result.returncode:
            raise ValueError(f"Upstream run failed. Inspect {output / 'stdout.log'}")

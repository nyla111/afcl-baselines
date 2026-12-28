"""Dispatch reviewed adapters without changing the method's training loop."""

import hashlib
import importlib
import json
from contextlib import redirect_stdout
from pathlib import Path

from baselines import nccl
from core.evaluation import inspect_run


def modes(entry):
    return [
        name
        for key, name in (("nccl_id", "smoke"), ("adapter", "config"))
        if entry.get(key)
    ]


def read_config(path, method):
    cfg = json.loads(path.read_bytes())
    if (
        not isinstance(cfg, dict)
        or set(cfg) != {"method", "parameters"}
        or cfg["method"] != method
    ):
        raise ValueError(f"Expected method={method} and parameters in {path}")
    if not isinstance(cfg["parameters"], dict):
        raise ValueError("parameters must be a JSON object")
    json.dumps(cfg, allow_nan=False)
    return cfg


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def launch(entry, seed, dest, config=None):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must fit uint32")
    if config is None:
        if not entry.get("nccl_id"):
            raise ValueError(
                "This method requires --config"
                if entry.get("adapter")
                else "Catalog only"
            )
        return nccl.run(entry, seed, dest)
    if not entry.get("adapter"):
        raise ValueError("No config adapter registered for this method")
    cfg = read_config(config, entry["id"])
    # Module names come from the reviewed registry, never the run config.
    adapter = importlib.import_module("baselines." + entry["adapter"])
    dest.mkdir(parents=True, exist_ok=False)
    artifacts = dest / "artifacts"
    artifacts.mkdir()
    snapshot = dest / "config.json"
    snapshot.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf8")
    manifest = dest / "launch.json"
    record = dict(
        id=entry["id"],
        adapter=entry["adapter"],
        seed=seed,
        config_sha256=digest(snapshot),
        paper_reproduced=False,
        status="failed",
    )
    try:
        with (
            (dest / "stdout.log").open("x", encoding="utf8") as log,
            redirect_stdout(log),
        ):
            summary = adapter.run(cfg["parameters"], seed, artifacts)
        if not isinstance(summary, dict) or not summary:
            raise ValueError("Adapter must return a nonempty summary dict")
        report = dest / "summary.json"
        report.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        record.update(status="completed", summary_sha256=digest(report))
    finally:
        manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


def check(path: Path, entries):
    manifest = path / "launch.json"
    if not manifest.exists():
        return inspect_run(path, entries)
    record = json.loads(manifest.read_bytes())
    if (
        record["status"] != "completed"
        or not record["adapter"]
        or record["adapter"] != entries[record["id"]].get("adapter")
    ):
        raise ValueError("Failed run or unknown adapter")
    if type(record["seed"]) is not int or not 0 <= record["seed"] < 2**32:
        raise ValueError("Invalid seed")
    read_config(path / "config.json", record["id"])
    for name in ("config", "summary"):
        if digest(path / (name + ".json")) != record[name + "_sha256"]:
            raise ValueError(f"Changed {name} file")
    return dict(
        id=record["id"],
        seed=record["seed"],
        mode="config",
        output=str(path),
        summary=json.loads((path / "summary.json").read_bytes()),
    )

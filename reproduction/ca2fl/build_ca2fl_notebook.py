"""Bundle the reviewed CA²FL implementation into an offline-editable GPU notebook."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def cell(kind, text):
    data = {
        "cell_type": kind,
        "source": text.strip().splitlines(keepends=True),
        "metadata": {},
    }
    if kind == "code":
        compile(text, "<cell>", "exec")
        data.update(execution_count=None, outputs=[])
    return data


def build():
    runner = (
        (HERE / "ca2fl.py")
        .read_text(encoding="utf8")
        .split('if __name__ == "__main__":')[0]
    )
    checks = (HERE / "verify_ca2fl_round.py").read_text(encoding="utf8")
    checks = checks[checks.index("PINS = ") : checks.index("def verify(")]
    intro = """# CA²FL on CIFAR-100

Private continuation of two seed-0 ResNet-18 runs. Attach the two original round-one checkpoints as private inputs. Each file is checked before loading. The notebook uses one GPU. It downloads the public CIFAR-100 archive with torchvision unless already cached. No tracking, cloud drive mount or credentials are needed.

Round 1 ran on CPU. Rounds 2 through 500 use the saved model, pull history, per-client deltas, and calibration sum. Per-round local shuffling uses the original seeds. Only rounds 496 through 500 contribute test scores. Keep the output directory private. Copies of the rolling checkpoints and final JSON files should be saved before the session ends.

This is a reconstruction with the CIFAR stem, no augmentation and fresh local batch normalization. See the repository's reproduction notes for assumptions. Full accuracy remains unverified until the final metrics and logs are reviewed."""
    prep = (
        checks
        + """
from types import SimpleNamespace
import torchvision
if not torch.cuda.is_available():
    raise RuntimeError("Select a free GPU runtime before continuing")
print(torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__, np.__version__)
root = Path("/kaggle/input") if Path("/kaggle/input").is_dir() else Path(".")
inputs = {}
for key, digest in PINS.items():
    hits = list(root.rglob(f"ca2fl_{key}_r1.pt"))
    if len(hits) != 1:
        raise ValueError(f"Need one round-one checkpoint for {key}")
    with hits[0].open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Wrong checkpoint for {key}")
    inputs[key] = hits[0]
print("Verified both checkpoint files")
"""
    )
    launch = """
for key, alpha in [("010",0.1),("001",0.01)]:
    output = Path(f"ca2fl_{key}_final.json")
    if output.exists():
        raise FileExistsError(output)
    args = SimpleNamespace(model="resnet18",seed=0,alpha=alpha,rounds=500,
        device="cuda", data=Path("/kaggle/temp/ca2fl_data") if Path("/kaggle").is_dir() else Path("data"),
        download=True,output=output,checkpoint=Path(f"ca2fl_{key}_progress.pt"),
        stop_after=None,resume=inputs[key])
    args.data.mkdir(parents=True,exist_ok=True)
    run(args)
    record = json.loads(output.read_bytes())
    assert len(record["trace"]) == 500
    assert [r["round"] for r in record["trace"] if "correct" in r] == list(range(496,501))
    print(alpha, record["summary"]["last_five_top1_percent"])
"""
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
            cell("markdown", intro),
            cell("code", runner),
            cell("code", prep),
            cell("code", launch),
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(build(), f, ensure_ascii=False, indent=1)
        f.write("\n")

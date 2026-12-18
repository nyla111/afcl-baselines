"""Build the separate round-475 diagnostic notebook for a private GPU runner."""

import argparse
import json

from reproduction.ca2fl.build_ca2fl_notebook import HERE, cell


def build():
    intro = """# CA²FL • Batch normalization sensitivity

Diagnostic only. Requires the private outputs of the full seed-0 run. Replay rounds 476 through 500 with the same client schedule and optimizer. For each of the last five trained models, evaluate the original client buffer average and a separate copy with batch normalization statistics recalculated from 5,000 pooled training inputs.

The second evaluation adds centralized access to unlabeled training images. It is not a paper reproduction or a federated benchmark score. Do not use the results for model selection. No test images are used for calibration."""
    runner = (
        (HERE / "ca2fl.py")
        .read_text(encoding="utf8")
        .split('if __name__ == "__main__":')[0]
    )
    check = (HERE / "ca2fl_bn.py").read_text(encoding="utf8")
    launch = """
from types import SimpleNamespace
import torchvision
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(),torch.__version__,torchvision.__version__,np.__version__,flush=True)
root=Path("/kaggle/input")
data=Path("/kaggle/temp/ca2fl_data")
data.mkdir(exist_ok=True,parents=True)
for key,alpha in [("010",0.1),("001",0.01)]:
    checkpoint, = root.rglob(f"ca2fl_{key}_progress.pt")
    result, = root.rglob(f"ca2fl_{key}_final.json")
    original=json.loads(result.read_bytes())
    assert original["summary"]["alpha"]==alpha
    assert len(original["trace"])==500
    assert checkpoint.stat().st_size==4802314319
    out=Path(f"bn_{key}.json")
    args=SimpleNamespace(model="resnet18",alpha=alpha,rounds=500,seed=0,
        device="cuda",data=data,download=True,resume=checkpoint,
        stop_after=None,checkpoint=None,output=out)
    run(args,evaluation_probe=probe)
    replay=json.loads(out.read_bytes())
    assert replay["summary"]["segments"][-1]["start_round"]==476
    assert replay["trace"][:475]==original["trace"][:475]
    same=sum(a["norm"]==b["norm"] for a,b in zip(original["trace"][-25:],replay["trace"][-25:]))
    values=[r["diagnostic"]["pooled_train_bn_correct"] for r in replay["trace"][-5:]]
    print("PAIRED",alpha,same,[r["correct"] for r in replay["trace"][-5:]],values,sum(values)/500,flush=True)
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
            cell("code", check),
            cell("code", launch),
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=str)
    options = parser.parse_args()
    with open(options.output, "x", encoding="utf8", newline="\n") as f:
        json.dump(build(), f, ensure_ascii=False, indent=1)
        f.write("\n")

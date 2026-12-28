"""Verify two pooled training traces and run the first ResNet-18 client on both splits."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torchvision.datasets import CIFAR100

from reproduction.ca2fl.ca2fl import (
    features,
    partition,
    schedule,
    vision_model,
    vision_step,
)


def digest(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def check(path, alpha, x, y):
    data = json.loads(path.read_bytes())
    summary = data["summary"]
    assert summary["model"] == "pooled" and summary["seed"] == 0
    assert summary["alpha"] == alpha and summary["rounds"] == 500
    assert summary["test_images"] == 0 and summary["last_five_top1_percent"] is None
    assert summary["max_reference_error"] < 1e-6
    groups, attempts = partition(y.numpy(), alpha, 0)
    assert summary["partition_draws"] == attempts
    assert digest([v.tolist() for v in groups]) == summary["assignments_sha256"]
    plan = list(schedule(0, 500))
    assert digest(plan) == summary["events_sha256"]
    delays = []
    visits = 0
    seen = set()
    for r, (row, events) in enumerate(zip(data["trace"], plan, strict=True)):
        assert row["round"] == r + 1 and row["events"] == list(map(list, events))
        assert math.isfinite(row["norm"]) and row["norm"] > 0
        assert row["images"] == 2 * sum(len(groups[c]) for c, _ in events)
        visits += row["images"]
        seen.update(c for c, _ in events)
        delays.extend(r - v for _, v in events)
    assert visits == summary["example_visits"]
    assert len(seen) == summary["clients_seen"] == 100
    assert len(delays) == summary["updates"] == 5000
    assert summary["cache_reuses"] == len(delays) - len(seen)
    assert min(delays) == 0
    client, version = plan[0][0]
    assert version == 0
    torch.manual_seed(0)
    model = vision_model("cpu")
    base = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    ids = groups[client]
    delta, buffers = vision_step(
        model, base, x, y, ids, torch.Generator().manual_seed(client), "cpu"
    )
    steps = 2 * math.ceil(len(ids) / 50)
    counts = [int(t) for k, t in buffers.items() if k.endswith("num_batches_tracked")]
    assert counts and set(counts) == {steps}
    assert all(torch.isfinite(t).all() for t in buffers.values())
    assert torch.isfinite(delta).all() and delta.norm() > 0
    return {
        "pooled": summary,
        "mean_pull_lag": sum(delays) / len(delays),
        "max_pull_lag": max(delays),
        "resnet18_first_client_only": {
            "client": client,
            "examples": len(ids),
            "steps": steps,
            "delta_l2": round(float(delta.norm()), 5),
            "parameters": base.numel(),
            "torch": str(torch.__version__),
            "test_images": 0,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".working/cifar100"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    dataset = CIFAR100(args.data, train=True, download=False)
    images, labels = features(dataset), torch.tensor(dataset.targets)
    output = []
    for value in (0.1, 0.01):
        item = check(args.results / f"ca2fl_{value}.json", value, images, labels)
        print(value, item["resnet18_first_client_only"], flush=True)
        output.append(item)
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        assert output == json.loads(target.read_bytes())
    else:
        with target.open("x", encoding="utf8", newline="\n") as f:
            json.dump(output, f, allow_nan=False, indent=2)
            f.write("\n")

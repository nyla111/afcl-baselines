"""Independent serial PyTorch SGD replay of one fixed rate on the same schedule."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from fedavg_mnist import crossing, load, schedule
from torch import nn


def replay(folder, index, cache):
    settings = json.loads((folder / "settings.json").read_bytes())
    row = json.loads((folder / f"rate_{index}.json").read_bytes())
    x, y, test, labels = load(cache)
    torch.set_num_threads(1)
    torch.manual_seed(settings["seed"])
    model = nn.Sequential(
        nn.Linear(784, 200),
        nn.ReLU(),
        nn.Linear(200, 200),
        nn.ReLU(),
        nn.Linear(200, 10),
    )
    for mod in model:
        if isinstance(mod, nn.Linear):
            nn.init.xavier_uniform_(mod.weight)
            nn.init.zeros_(mod.bias)
    opt = torch.optim.SGD(model.parameters(), lr=row["lr"])
    local = list(model.parameters())
    global_state = [p.detach().clone() for p in local]

    @torch.no_grad()
    def restore():
        for p, v in zip(local, global_state):
            p.copy_(v)

    @torch.no_grad()
    def score():
        restore()
        return int((model(test).argmax(1) == labels).sum())

    correct = [score()]
    h = hashlib.sha256()
    m = settings["clients"]
    shared_rounds = len(row["correct"]) - 1
    for i, (clients, ids) in enumerate(
        schedule(settings["seed"], m, settings["max_rounds"]), 1
    ):
        if i <= shared_rounds:
            h.update(clients.numpy().astype("<i8").tobytes())
            h.update(ids.numpy().astype("<i8").tobytes())
        updates = []
        for batches in ids:
            restore()
            for b in batches:
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x[b]), y[b])
                loss.backward()
                opt.step()
            updates.append([p.detach().clone() for p in local])
        global_state = [torch.stack(values).mean(0) for values in zip(*updates)]
        correct.append(score())
        if i % 10 == 0:
            print(i, correct[-1], flush=True)
        if i >= shared_rounds and max(correct) >= 9700:
            break
    assert h.hexdigest() == row["draws"]
    diff = [a - b for a, b in zip(correct, row["correct"])]
    report = {
        "seed": settings["seed"],
        "index": index,
        "lr": row["lr"],
        "matched_draws": h.hexdigest(),
        "correct": correct,
        "first_difference": next((i for i, x in enumerate(diff) if x), None),
        "max_abs_count_difference": max(map(abs, diff)),
        "serial_crossing": crossing(correct),
        "batched_crossing": row["first_crossing"],
    }
    print(report)
    with (folder / f"serial_full_{index}.json").open("x") as out:
        json.dump(report, out, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--index", type=int, default=2)
    ap.add_argument("--cache", type=Path, default=Path(".working/mnist"))
    a = ap.parse_args()
    replay(a.folder, a.index, a.cache)

"""CPU reconstruction of McMahan et al., Table 1, MNIST 2NN, IID, E=1, B=10.

The test-accuracy envelope is specific to the paper. Never select a benchmark
model from this experiment. Train and evaluate all rates on common draws.
"""

import argparse
import gzip
import hashlib
import json
import math
import platform
import struct
import time
import urllib.request
from pathlib import Path

import torch
from torch import nn

FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
# Fixed before training. Log spacing of 1/6 decade, center first.
INDICES = [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5]


def load(root):
    root.mkdir(parents=True, exist_ok=True)
    tensors = []
    for name, digest in FILES.items():
        path = root / name
        if path.exists():
            raw = path.read_bytes()
        else:
            with urllib.request.urlopen(URL + name, timeout=90) as response:
                raw = response.read()
        if hashlib.md5(raw, usedforsecurity=False).hexdigest() != digest:
            raise ValueError(f"Invalid MNIST digest for {name}")
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        n = 60000 if name.startswith("train") else 10000
        image = "images" in name
        header = (
            struct.pack(">IIII", 2051, n, 28, 28)
            if image
            else struct.pack(">II", 2049, n)
        )
        data = gzip.decompress(raw)
        if not data.startswith(header) or len(data) != len(header) + n * (
            784 if image else 1
        ):
            raise ValueError(f"Invalid IDX header or length for {name}")
        t = torch.frombuffer(bytearray(data[len(header) :]), dtype=torch.uint8)
        tensors.append(t.reshape(n, 784).float().div_(255) if image else t.long())
    return tensors


def initialize(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(784, 200),
        nn.ReLU(),
        nn.Linear(200, 200),
        nn.ReLU(),
        nn.Linear(200, 10),
    )
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    assert sum(p.numel() for p in model.parameters()) == 199210
    return [
        p.detach().t().contiguous() if p.ndim == 2 else p.detach()
        for p in model.parameters()
    ]


def schedule(seed, clients, rounds):
    gen = torch.Generator().manual_seed(seed + 1000)
    ids = torch.randperm(60000, generator=gen).reshape(100, 600)
    for _ in range(rounds):
        chosen = torch.randperm(100, generator=gen)[:clients]
        orders = torch.stack([torch.randperm(600, generator=gen) for _ in chosen])
        yield chosen, ids[chosen].gather(1, orders).reshape(clients, 60, 10)


def average(parameters, data, labels, lr):
    """Batched independent local SGD with mean cross-entropy, then equal-weight FedAvg."""
    m, steps, batch = labels.shape
    copies = [p.repeat(m, 1, 1) for p in parameters]
    w1, b1, w2, b2, w3, b3 = copies
    for t in range(steps):
        x = data[:, t]
        h = torch.baddbmm(b1, x, w1).relu_()
        z = torch.baddbmm(b2, h, w2).relu_()
        d3 = torch.baddbmm(b3, z, w3).softmax(-1)
        d3.scatter_add_(2, labels[:, t, :, None], -torch.ones_like(d3[:, :, :1]))
        d2 = torch.bmm(d3, w3.transpose(1, 2)).masked_fill_(z <= 0, 0)
        d1 = torch.bmm(d2, w2.transpose(1, 2)).masked_fill_(h <= 0, 0)
        for w, b, a, grad in ((w1, b1, x, d1), (w2, b2, h, d2), (w3, b3, z, d3)):
            w.baddbmm_(a.transpose(1, 2), grad, alpha=-lr / batch)
            b.add_(grad.sum(1, keepdim=True), alpha=-lr / batch)
    return [v.mean(0).reshape_as(p) for v, p in zip(copies, parameters)]


def count(params, x, y):
    w1, b1, w2, b2, w3, b3 = params
    z = torch.addmm(b1, x, w1).relu_()
    z = torch.addmm(b2, z, w2).relu_()
    logits = torch.addmm(b3, z, w3)
    if not torch.isfinite(logits).all():
        return None
    return int((logits.argmax(1) == y).sum())


def crossing(curve, target=9700):
    best = 0
    for i, n in enumerate(curve):
        if n >= target:
            return 0.0 if i == 0 else i - 1 + (target - best) / (n - best)
        best = max(best, n)
    return None


def run(args):
    torch.set_num_threads(args.threads)
    x, y, test, truth = load(args.cache)
    initial = initialize(args.seed)
    path = args.output
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "seed": args.seed,
        "clients": args.clients,
        "threads": args.threads,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "max_rounds": args.rounds,
        "files": FILES,
        "indices": INDICES,
        "script_sha256": hashlib.sha256(
            Path(__file__).read_text(encoding="utf8").encode()
        ).hexdigest(),
    }
    cfg = path / "settings.json"
    if cfg.exists():
        if json.loads(cfg.read_bytes()) != meta:
            raise ValueError("Settings differ, choose a new output folder")
    else:
        with cfg.open("x") as f:
            json.dump(meta, f, indent=2)
    envelope = []
    started = time.monotonic()
    for j in INDICES:
        lr = 0.1 * 10 ** (j / 6)
        dst = path / f"rate_{j}.json"
        # Once the envelope crosses, later rounds cannot improve the first crossing.
        incumbent = crossing(envelope)
        limit = args.rounds if incumbent is None else math.ceil(incumbent)
        if dst.exists():
            row = json.loads(dst.read_bytes())
            assert row["lr"] == lr and row["limit"] == limit
        else:
            weights = initial
            curve = [count(weights, test, truth)]
            draws = hashlib.sha256()
            reason = "cap" if incumbent is None else "incumbent"
            for r, (clients, ids) in enumerate(
                schedule(args.seed, args.clients, limit), 1
            ):
                draws.update(clients.numpy().astype("<i8").tobytes())
                draws.update(ids.numpy().astype("<i8").tobytes())
                weights = average(weights, x[ids], y[ids], lr)
                n = count(weights, test, truth)
                if n is None:
                    reason = "nonfinite"
                    break
                curve.append(n)
                if r == 1 or r % 25 == 0:
                    print(j, r, n, round(time.monotonic() - started, 1), flush=True)
                if n >= 9700:
                    reason = "hit"
                    break
            row = {
                "index": j,
                "lr": lr,
                "limit": limit,
                "correct": curve,
                "reason": reason,
                "draws": draws.hexdigest(),
                "first_crossing": crossing(curve),
            }
            with dst.open("x") as f:
                json.dump(row, f, allow_nan=False)
        for i, n in enumerate(row["correct"]):
            if i == len(envelope):
                envelope.append(n)
            else:
                envelope[i] = max(envelope[i], n)
        print(
            "rate",
            j,
            row["reason"],
            row["first_crossing"],
            "envelope",
            crossing(envelope),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path(".working/mnist"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--rounds", type=int, default=120)
    p.add_argument("--clients", type=int, choices=(1, 10, 20, 50, 100), default=10)
    run(p.parse_args())

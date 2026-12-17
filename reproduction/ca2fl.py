"""CA²FL Algorithm 2 reconstruction. CIFAR-100, 100 clients, 20 active, buffers of 10.

The fast default is a training-only protocol check. The ResNet-18 path is an
explicit reconstruction with separate, documented choices for the stem and BN.
"""

import argparse
import hashlib
import heapq
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def partition(labels, alpha, seed):
    """Allocate every training row once. Reject partitions with an empty client."""
    rng = np.random.default_rng(seed)
    for attempt in range(1000):
        blocks = [[] for _ in range(100)]
        for label in range(100):
            ids = rng.permutation(np.flatnonzero(labels == label))
            counts = rng.multinomial(len(ids), rng.dirichlet(np.full(100, alpha)))
            for group, chunk in zip(
                blocks, np.split(ids, counts.cumsum()[:-1]), strict=True
            ):
                group.extend(chunk.tolist())
        if all(blocks):
            assert sorted(i for block in blocks for i in block) == list(
                range(len(labels))
            )
            return [torch.tensor(v) for v in blocks], attempt + 1
    raise ValueError("No partition with every client represented")


def schedule(seed, rounds):
    """Dispatch before applying the Mth arrival. Avoid duplicate clients within a buffer."""
    rng = random.Random(seed)
    groups = [(0.5, 1)] * 80 + [(1, 2)] * 10 + [(2, 3)] * 10
    rng.shuffle(groups)
    queue = []
    members = set()

    def launch(t, version):
        free = sorted(set(range(100)) - members - {job[1] for job in queue})
        client = rng.choice(free)
        heapq.heappush(queue, (t + rng.uniform(*groups[client]), client, version))

    for _ in range(20):
        launch(0, 0)
    for r in range(rounds):
        members.clear()
        events = []
        for _ in range(10):
            t, client, version = heapq.heappop(queue)
            members.add(client)
            events.append((client, version))
            launch(t, r)
        assert len(queue) == 20 and len(members) == 10
        yield events


class Calibration:
    """Use the pre-buffer snapshot of h and replace each accepted client's cached delta."""

    def __init__(self, clients):
        self.n = clients
        self.cache = {}
        self.total = None

    def apply(self, updates):
        if not updates or len({c for c, _ in updates}) != len(updates):
            raise ValueError("Require one update per distinct client")
        if self.total is None:
            self.total = torch.zeros_like(updates[0][1], dtype=torch.float64)
        residual = torch.zeros_like(self.total)
        for c, d in updates:
            if (
                not 0 <= c < self.n
                or d.shape != self.total.shape
                or not torch.isfinite(d).all()
            ):
                raise ValueError("Invalid client delta")
            residual.add_(d)
            if c in self.cache:
                residual.sub_(self.cache[c])
        direction = self.total / self.n + residual / len(updates)
        self.total.add_(residual)
        for c, d in updates:
            self.cache[c] = d.clone()
        return direction.to(updates[0][1].dtype)


def pooled_step(base, x, y, ids, gen):
    """One affine classifier with exact minibatch CE gradients and SGD momentum."""
    weights = base.clone()
    velocity = torch.zeros_like(base)
    for _ in range(2):
        for batch in ids[torch.randperm(len(ids), generator=gen)].split(50):
            features = x[batch]
            residual = (features @ weights).softmax(dim=1)
            residual[torch.arange(len(batch)), y[batch]] -= 1
            velocity.mul_(0.9).add_(weights, alpha=0.0001)
            velocity.addmm_(features.T, residual, alpha=1 / len(batch))
            weights.add_(velocity, alpha=-0.01)
    return weights - base


def vision_model(device):
    from torchvision.models import resnet18

    net = resnet18(weights=None, num_classes=100)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net.to(device)


def vision_step(model, base, x, y, ids, gen, device):
    # Parameters use CA²FL. Reset local BN buffers and pool the accepted client buffers at the server.
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(base.to(device).clone(), model.parameters())
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4
    )
    for _ in range(2):
        for batch in ids[torch.randperm(len(ids), generator=gen)].split(50):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[batch].to(device)), y[batch].to(device))
            loss.backward()
            optimizer.step()
    bn = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
    final = torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu()
    return final - base, bn


def features(ds):
    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
    sd = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
    return (
        torch.from_numpy(ds.data)
        .permute(0, 3, 1, 2)
        .float()
        .div_(255)
        .sub_(mean)
        .div_(sd)
    )


def last_five(rows, n):
    """Report both standard deviation conventions when the divisor is unspecified."""
    tail = rows[-5:]
    if n <= 0 or len(tail) != 5 or any(not 0 <= row["correct"] <= n for row in tail):
        raise ValueError("Expected five valid correct counts")
    scores = 100.0 * np.array([row["correct"] for row in tail]) / n
    return {
        "last_five_top1_percent": float(scores.mean()),
        "last_five_population_sd_pp": float(scores.std()),
        "last_five_sample_sd_pp": float(scores.std(ddof=1)),
    }


def run(args, *, evaluation_probe=None):
    from torchvision.datasets import CIFAR100

    if args.output.exists():
        raise FileExistsError(args.output)
    if args.stop_after is not None and not 1 <= args.stop_after < args.rounds:
        raise ValueError("Stop must be inside the planned run")
    if args.stop_after and not args.checkpoint:
        raise ValueError("A partial run requires a checkpoint path")
    if args.checkpoint and args.checkpoint.exists():
        raise FileExistsError(args.checkpoint)
    if args.checkpoint == args.output:
        raise ValueError("Separate output and checkpoint paths required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    train = CIFAR100(args.data, train=True, download=args.download)
    y = torch.tensor(train.targets)
    assert len(y) == 50000 and torch.bincount(y).tolist() == [500] * 100
    groups, attempts = partition(y.numpy(), args.alpha, args.seed)
    ids_hash = hashlib.sha256(
        json.dumps([a.tolist() for a in groups]).encode()
    ).hexdigest()
    small = args.model == "pooled"
    if small:
        x = torch.cat(
            [F.avg_pool2d(features(train), 8).flatten(1), torch.ones(len(y), 1)], dim=1
        )
        state = torch.zeros(49, 100)
    else:
        x = features(train)
        model = vision_model(args.device)
        state = torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu()
        test = CIFAR100(args.data, train=False, download=False)
        xt, yt = features(test), torch.tensor(test.targets)
    del train
    plan = list(schedule(args.seed, args.rounds))
    protocol = {
        "version": 1,
        "model": args.model,
        "alpha": args.alpha,
        "seed": args.seed,
        "rounds": args.rounds,
        "assignments_sha256": ids_hash,
        "events_sha256": hashlib.sha256(json.dumps(plan).encode()).hexdigest(),
    }
    print(protocol, flush=True)
    # Deterministic lazy evaluation of independent jobs using their immutable pull snapshots.
    last = {v: r for r, events in enumerate(plan) for _, v in events}
    history = {}
    cache = Calibration(100)
    rows = []
    max_error = 0.0
    revisits = 0
    segments = []
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["protocol"] != protocol:
            raise ValueError("Checkpoint and requested protocol differ")
        rows = saved["trace"]
        if not 0 < len(rows) < (args.stop_after or args.rounds):
            raise ValueError("Invalid resume boundary")
        if any(row["events"] != plan[i] for i, row in enumerate(rows)):
            raise ValueError("Unexpected event trace")
        state, history = saved["state"], saved["history"]
        cache.total, cache.cache = saved["total"], saved["cache"]
        revisits, max_error = saved["revisits"], saved["max_error"]
        segments = saved["segments"]
        del saved
    first = len(rows)
    segments.append(
        {
            "start_round": first + 1,
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "device": args.device,
        }
    )
    for r, events in enumerate(plan):
        if r < first:
            continue
        if r in last:
            history[r] = state
        updates = []
        stats = []
        for client, version in events:
            base = history[version]
            gen = torch.Generator().manual_seed(1000000 * args.seed + 1000 * r + client)
            if small:
                delta = pooled_step(base, x, y, groups[client], gen)
            else:
                delta, bn = vision_step(
                    model, base, x, y, groups[client], gen, args.device
                )
                stats.append(bn)
            updates.append((client, delta))
            if not small and r == first:
                print(
                    "client",
                    client,
                    len(groups[client]),
                    round(float(delta.norm()), 6),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        revisits += sum(c in cache.cache for c, _ in updates)
        if small:
            # Direct Eq. 4.1 using a full matrix, independently of the running sum.
            all_cached = torch.zeros((100, *state.shape), dtype=torch.float64)
            for c, value in cache.cache.items():
                all_cached[c] = value.double()
            check = all_cached.mean(0) + torch.stack(
                [d.double() - all_cached[c] for c, d in updates]
            ).mean(0)
        direction = cache.apply(updates)
        if small:
            error = (check.float() - direction).abs().max().item()
            max_error = max(max_error, error)
            assert error < 1e-6
        state = state + direction
        assert torch.isfinite(state).all()
        history = {k: v for k, v in history.items() if last[k] > r}
        item = {
            "round": r + 1,
            "events": events,
            "norm": float(direction.norm()),
            "images": 2 * sum(len(groups[c]) for c, _ in events),
        }
        if not small and r >= args.rounds - 5:
            with torch.no_grad():
                torch.nn.utils.vector_to_parameters(
                    state.to(args.device).clone(), model.parameters()
                )
                for k, v in model.named_buffers():
                    buf = torch.stack([s[k] for s in stats])
                    v.copy_(buf.mean(0) if buf.is_floating_point() else buf.amax(0))
                model.eval()
                pred = torch.cat(
                    [model(t.to(args.device)).cpu() for t in xt.split(100)]
                )
                assert torch.isfinite(pred).all()
                item["correct"] = int((pred.argmax(1) == yt).sum())
                if evaluation_probe is not None:
                    item["diagnostic"] = evaluation_probe(model, x, xt, yt)
                    print(r + 1, item["correct"], item["diagnostic"], flush=True)
        rows.append(item)
        if (
            args.checkpoint
            and r + 1 < args.rounds
            and (r + 1 == args.stop_after or (r + 1) % 25 == 0)
        ):
            args.checkpoint.parent.mkdir(exist_ok=True, parents=True)
            temp = args.checkpoint.with_suffix(".pending")
            with temp.open("xb") as out:
                torch.save(
                    {
                        "protocol": protocol,
                        "trace": rows,
                        "state": state,
                        "history": history,
                        "total": cache.total,
                        "cache": cache.cache,
                        "revisits": revisits,
                        "max_error": max_error,
                        "segments": segments,
                    },
                    out,
                )
            temp.replace(args.checkpoint)
            print(
                "Saved round",
                r + 1,
                args.checkpoint,
                args.checkpoint.stat().st_size,
                item["images"],
                item["norm"],
                flush=True,
            )
            if r + 1 == args.stop_after:
                return
        if (r + 1) % 100 == 0:
            print(
                args.alpha,
                r + 1,
                len(cache.cache),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    results = {
        "model": args.model,
        "alpha": args.alpha,
        "seed": args.seed,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "rounds": args.rounds,
        "clients_seen": len(cache.cache),
        "train_rows": len(y),
        "assignments_sha256": ids_hash,
        "partition_draws": attempts,
        "min_rows": min(map(len, groups)),
        "max_rows": max(map(len, groups)),
        "updates": 10 * len(rows),
        "cache_reuses": revisits,
        "example_visits": sum(e["images"] for e in rows),
        "max_reference_error": max_error if small else None,
        "test_images": 0 if small else len(yt),
        "last_five_top1_percent": None,
        "paper_match_certified": False,
        "events_sha256": hashlib.sha256(json.dumps(plan).encode()).hexdigest(),
    }
    if not small:
        results.update(last_five(rows, len(yt)))
        results["segments"] = segments
    print(results)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as out:
        json.dump({"summary": results, "trace": rows}, out, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path(".working/cifar100"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--alpha", type=float, choices=[0.1, 0.01], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--model", choices=["pooled", "resnet18"], default="pooled")
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--output", type=Path, required=True)
    opt = p.parse_args()
    if opt.rounds < 5 or opt.seed < 0 or not __debug__:
        p.error("Require >=5 rounds, seed >=0 and enabled assertions")
    run(opt)

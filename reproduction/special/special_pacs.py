"""Independent SPECIAL reconstruction for PACS, separate from common benchmarking."""

import argparse
import hashlib
import io
import json
import random
import shutil
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.nn import functional as F

REV = "394113073258ead631f617d2e13bb377c0715c4b"
SHA = "4fc041ee92eec6043fe6e2859e8bdd138e5f958bc621afd153879812cbe65ff5"
URL = f"https://huggingface.co/datasets/flwrlabs/pacs/resolve/{REV}/data/train-00000-of-00001.parquet"
DOMAINS = ("sketch", "cartoon", "photo", "art_painting")
SEEDS = (25, 225, 2025)


def prepare(folder):
    import pyarrow.parquet as pq

    source = folder / "pacs.parquet"
    with urlopen(URL, timeout=120) as stream, source.open("xb") as out:
        shutil.copyfileobj(stream, out)
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected PACS data hash")
    table = pq.read_table(source)
    if len(table) != 9991:
        raise ValueError("Unexpected PACS size")
    domains = np.array(
        [s.lower().replace(" ", "_") for s in table["domain"].to_pylist()]
    )
    labels = np.array(table["label"].to_pylist(), dtype=np.int64)
    if set(domains) != set(DOMAINS) or set(labels) != set(range(7)):
        raise ValueError(
            f"Unexpected PACS schema: {np.unique(domains)}, {np.unique(labels)}"
        )
    images = np.lib.format.open_memmap(
        folder / "images.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(table), 224, 224, 3),
    )
    for i, row in enumerate(table["image"]):
        with Image.open(io.BytesIO(row.as_py()["bytes"])) as image:
            images[i] = np.asarray(
                image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            )
    images.flush()
    np.save(folder / "labels.npy", labels)
    np.save(folder / "domains.npy", domains)
    print("PACS_DATA", [int((domains == d).sum()) for d in DOMAINS], flush=True)


def partition(labels, domains, seed):
    rng = np.random.default_rng(seed)
    for domain in DOMAINS:
        test = []
        blocks = [[] for _ in range(8)]
        for k in range(7):
            indices = rng.permutation(
                np.flatnonzero((domains == domain) & (labels == k))
            )
            n = round(len(indices) * 0.2)
            test.extend(indices[:n].tolist())
            counts = rng.multinomial(len(indices) - n, rng.dirichlet(np.full(8, 0.3)))
            for ids, group in zip(
                blocks, np.split(indices[n:], counts.cumsum()[:-1]), strict=True
            ):
                ids.extend(group.tolist())
        if (
            not all(blocks)
            or sorted(test + [index for block in blocks for index in block])
            != np.flatnonzero(domains == domain).tolist()
        ):
            raise ValueError(f"Invalid partition in {domain}")
        yield blocks, test


@torch.no_grad()
def combine(model, mean, anchor, task):
    """Algorithm 1 and Eq. 6. Treat nonparameter floating buffers as client means."""
    for name, v in model.state_dict().items():
        if name in anchor:
            v.lerp_(mean[name], 1 / task)
            if task > 1:
                v.lerp_(anchor[name], 0.05 / 1.05)
        else:
            v.copy_(mean[name])


def metrics(counts):
    if len(counts) != 4 or [len(row) for row in counts] != [1, 2, 3, 4]:
        raise ValueError("Incomplete evaluation matrix")
    for i, row in enumerate(counts):
        for j, (hits, total) in enumerate(row):
            if not (0 <= hits <= total and total > 0 and total == counts[j][j][1]):
                raise ValueError(f"Invalid counts for task {i}, domain {j}")
    acc = [[100 * h / t for h, t in row] for row in counts]
    return [sum(acc[-1]) / 4, sum(acc[-1][i] - acc[i][i] for i in range(3)) / 3]


def run(folder, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    labels = np.load(folder / "labels.npy")
    domains = np.load(folder / "domains.npy")
    images = (
        torch.from_numpy(np.load(folder / "images.npy", mmap_mode="c"))
        .cuda()
        .permute(0, 3, 1, 2)
    )
    y = torch.from_numpy(labels).cuda()
    center = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    scale = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def get(ids):
        x = images[ids].contiguous(memory_format=torch.channels_last).float()
        return x.div_(255.0).sub_(center).div_(scale)

    def net():
        return torchvision.models.resnet18(weights=None, num_classes=7).to(
            device="cuda", memory_format=torch.channels_last
        )

    model, client = net(), net()
    optimizer = torch.optim.SGD(client.parameters(), lr=0.001)
    result = dict(
        seed=seed,
        sha256=SHA,
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(),
        tasks=[],
        counts=[],
    )
    tests = []
    path = Path(f"special_{seed}.json")
    if path.exists():
        raise FileExistsError(path)
    start = time.monotonic()
    for task, (blocks, test) in enumerate(partition(labels, domains, seed), 1):
        anchor = {k: v.detach().clone() for k, v in model.named_parameters()}
        tests.append(torch.tensor(test, device="cuda"))
        record = dict(
            domain=DOMAINS[task - 1],
            train_sizes=list(map(len, blocks)),
            test_size=len(test),
            partition_sha256=hashlib.sha256(
                json.dumps([blocks, test]).encode()
            ).hexdigest(),
            selected=[],
        )
        result["tasks"].append(record)
        groups = [torch.tensor(b, device="cuda") for b in blocks]
        for r in range(30):
            selected = random.sample(range(8), 4)
            record["selected"].append(selected)
            avg = {}
            optimizer.param_groups[0]["lr"] = 0.001 * 0.96**r
            for c in selected:
                client.load_state_dict(model.state_dict())
                client.train()
                for _ in range(5):
                    ids = groups[c][torch.randperm(len(groups[c]), device="cuda")]
                    for batch in ids.split(32):
                        optimizer.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(client(get(batch)), y[batch])
                        loss.backward()
                        optimizer.step()
                for k, v in client.state_dict().items():
                    if k not in avg:
                        avg[k] = v.clone()
                    elif v.is_floating_point():
                        avg[k].add_(v)
                    else:
                        avg[k] = torch.maximum(avg[k], v)
            for v in avg.values():
                if v.is_floating_point():
                    v.div_(4)
            combine(model, avg, anchor, task)
            if (r + 1) % 10 == 0:
                if not loss.detach().isfinite().item():
                    raise FloatingPointError("Nonfinite client loss")
                print(
                    "PACS_ROUND",
                    seed,
                    task,
                    r + 1,
                    round(time.monotonic() - start),
                    flush=True,
                )
        model.eval()
        row = []
        with torch.no_grad():
            for test_ids in tests:
                logits = torch.cat([model(get(batch)) for batch in test_ids.split(64)])
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite test output")
                row.append(
                    [int((logits.argmax(1) == y[test_ids]).sum()), len(test_ids)]
                )
        result["counts"].append(row)
        print("PACS_TASK", seed, task, json.dumps(row), flush=True)
        if task == 4:
            result["acc_bwt"] = metrics(result["counts"])
            print(
                "PACS_FINAL",
                seed,
                json.dumps(result["counts"]),
                json.dumps(result["acc_bwt"]),
                flush=True,
            )
        path.write_text(json.dumps(result))


def launch():
    import os
    import subprocess
    import sys

    slots = min(2, torch.cuda.device_count())
    if not slots:
        raise RuntimeError("Free GPU required")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        prepare(folder)
        for i in range(0, len(SEEDS), slots):
            workers = []
            for device, seed in enumerate(SEEDS[i : i + slots]):
                env = dict(
                    os.environ, CUDA_VISIBLE_DEVICES=str(device), OMP_NUM_THREADS="1"
                )
                workers.append(
                    subprocess.Popen(
                        [sys.executable, "-u", __file__, str(folder), str(seed)],
                        env=env,
                    )
                )
            if any([worker.wait() != 0 for worker in workers]):
                raise RuntimeError("Check PACS worker logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("seed", type=int, nargs="?", choices=SEEDS)
    args = parser.parse_args()
    if args.folder:
        run(args.folder, args.seed)
    else:
        launch()

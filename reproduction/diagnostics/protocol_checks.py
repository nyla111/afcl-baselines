"""Offline checks of GLFC and the pinned NCCL survey implementations."""

import argparse
import ast
import json
import math
import sys
import tempfile
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset
from torchvision.datasets import CIFAR100

from baselines import nccl
from reproduction.diagnostics.build_glfc import REV, sources


def rate_trace(repo):
    tree = ast.parse(sources(repo)["GLFC.py"])
    (cls,) = [
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GLFC_model"
    ]
    (train,) = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "train"
    ]
    observed = []

    class Recorder:
        def SGD(self, *args, **kwargs):
            self.opt = torch.optim.SGD(*args, **kwargs)
            return self.opt

        def __iter__(self):
            observed.append(self.opt.param_groups[0]["lr"])
            return iter(())

    recorder = Recorder()
    scope = {"optim": recorder, "model_to_device": lambda model, *_: model}
    # Only the inspected train method from the pinned tree, with an empty loader.
    exec(compile(ast.Module([train], []), "GLFC.py", "exec"), scope)  # noqa: S102
    client = SimpleNamespace(
        model=nn.Linear(1, 1),
        device="cpu",
        learning_rate=2.0,
        task_size=10,
        epochs=20,
        old_model=None,
        signal=False,
        train_loader=recorder,
    )
    for r in range(100):
        client.numclass = 10 * (r // 10 + 1)
        scope["train"](client, r, [None, None])
    reference = ([2.0] * 100 + [0.4] * 50 + [0.08] * 30 + [0.016] * 20) * 10
    if len(observed) != 2000 or observed != observed[:200] * 10:
        raise ValueError("Unexpected epoch count or task schedule")
    return dict(
        revision=REV,
        rates_and_epoch_counts=[[k, len(list(g))] for k, g in groupby(observed[:200])],
        differing_epochs=sum(x != y for x, y in zip(observed, reference, strict=True)),
        total=len(observed),
    )


# SPECIAL Table 10. Integer units of 0.0001, in published order.
VLCS = [
    [6126, 4938, 4472, 4953],
    [5679, 4646, 4215, 4755],
    [5840, 4887, 4358, 4449],
    [5214, 3932, 3805, 4208],
    [6192, 4681, 4305, 4754],
    [6971, 5530, 4215, 4260],
    [6933, 5229, 4532, 4604],
    [6477, 4721, 4447, 4822],
    [7056, 5385, 4813, 4715],
]


def possible(scores, size):
    # A mean of three per-example accuracies must be an integer divided by 3n.
    # Accept either direction at exact half-unit ties.
    for value in scores:
        remainder = (3 * size * value) % 10000
        if 2 * min(remainder, 10000 - remainder) > 3 * size:
            return False
    return True


def denominator_check():
    sizes = [
        next(n for n in range(1, 7487) if possible(column, n))
        for column in zip(*VLCS, strict=True)
    ]
    return dict(min_sizes=sizes, minimum_total=sum(sizes), dataset_images=7486)


def replay(data):
    from nccl_benchmark.survey.strategies import ReFed

    train = CIFAR100(data, train=True, download=False)
    inputs = torch.tensor(train.data[:64]).flatten(1).float() / 255
    labels = torch.tensor(train.targets[:64])
    args = SimpleNamespace(
        client_optimizer="sgd",
        wd=0.0,
        survey_refed_mix=0.5,
        survey_refed_epochs=40,
        survey_refed_lr=0.01,
        batch_size=64,
        num_workers=0,
    )
    torch.manual_seed(0)
    model = nn.Linear(3072, 100)
    original = torch.autograd.grad
    norms = []

    def capture(*args, **kwargs):
        grads = original(*args, **kwargs)
        norms.append(sum(g.detach().square().sum() for g in grads))
        return grads

    strategy = ReFed(model, args, None, "cpu")
    with patch.object(torch.autograd, "grad", capture):
        kept = strategy.select_replay(0, TensorDataset(inputs, labels), 16).indices
    sq = torch.stack(norms).reshape(40, 64)
    weights = torch.arange(1, 41, dtype=torch.float64).view(-1, 1)

    def ranking(values):
        return values.sum(0).argsort(descending=True, stable=True).tolist()

    adapter = ranking(sq.sqrt().double() * weights)
    if kept != adapter[:16]:
        raise ValueError("Failed to reconstruct adapter's ranking")
    early = ranking(sq.double() / weights)

    def changed(other):
        return [k for k in range(1, 64) if set(adapter[:k]) != set(other[:k])]

    return dict(
        training_indices=[0, 63],
        epochs=len(sq),
        capacity=16,
        adapter=kept,
        equations_4_5=early[:16],
        overlap=len(set(kept) & set(early[:16])),
        changed_capacities=changed(early),
        changed_weights_only=changed(ranking(sq.sqrt().double() / weights)),
    )


def domain_checks():
    from nccl_benchmark.personalized import PFedDIL
    from nccl_benchmark.special import Special
    from nccl_benchmark.training import state_copy

    stream = SimpleNamespace(protocol={"scenario": "domain-il"})
    args = SimpleNamespace(dataset="vlcs", special_lambda=0.4, special_lr_decay=0.96)
    model = nn.Linear(1, 1, bias=False).double()
    model.weight.data.fill_(1.0)
    server = Special(model, args, stream, "cpu")
    errors = []
    for task in range(1, 5):
        server.begin_task(task - 1, [], [])
        value = 1.0
        for _ in range(20):
            result = server.project_update(
                {"weight": torch.tensor(value, dtype=torch.float64)},
                {"weight": torch.tensor(3.0, dtype=torch.float64)},
            )
            value = value + (3.0 - value) / task
            if task > 1:
                value = (value + 0.4) / 1.4
            errors.append(abs(result["weight"].item() - value))

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(1, 2)

        def forward_features(self, x):
            return x

    args = SimpleNamespace(
        dataset="domainnet", client_num_in_total=2, pfeddil_threshold=None
    )
    client = PFedDIL(Classifier(), args, stream, "cpu")
    inputs = torch.ones(1, 1)

    def snapshot(prob, membership):
        fc = client.personal_model.fc
        fc.weight.data.zero_()
        fc.bias.data.copy_(torch.tensor([prob, 1 - prob]).log())
        client.auxiliary.weight.data.zero_()
        client.auxiliary.bias.data.fill_(torch.logit(torch.tensor(membership)).item())
        return state_copy(client.personal_model), state_copy(client.auxiliary)

    client.history[0] = [snapshot(0.9, 0.75), snapshot(0.1, 0.25)]
    first = client.predict(inputs).exp()[0, 0].item()
    client.history[1] = [snapshot(0.1, 0.5)]
    pooled = client.predict(inputs).exp()[0, 0].item()
    return dict(
        special=dict(
            project_updates=len(errors), max_error=max(errors), vlcs=denominator_check()
        ),
        pfeddil=dict(
            default_domainnet=client.threshold,
            table3_domainnet=0.8,
            first_client=round(first, 6),
            pooled=round(pooled, 6),
        ),
    )


def drift_check():
    from nccl_benchmark.protocols.rcfcl_trainer import RCFCLTrainer

    class IdentityFeatures(nn.Module):
        def forward_features(self, images):
            return images

    # Orthogonal pairs centered on the same midpoint, all four costs equal.
    points = torch.eye(2, dtype=torch.float64) * math.sqrt(0.19)
    images = (0.5 + torch.cat([points, -points])).view(4, 2, 1, 1)
    labels = torch.zeros(2, dtype=torch.long)
    loader = SimpleNamespace(dataset=TensorDataset(images[::2], labels))
    generator = nn.Identity()
    generator.num_classes = 1
    model = IdentityFeatures()
    trainer = RCFCLTrainer(model, generator, nn.Identity(), SimpleNamespace(), "cpu")
    scores, diag = trainer.detect_drift(loader, images[1::2], labels, model, [0], 0)
    # The printed negative sign minimizes entropy at either permutation plan.
    literal = 0.38 + 0.05 * math.log(2)
    return dict(
        tau=0.4,
        epsilon=0.05,
        printed_objective=literal,
        printed_margin=literal - 0.4,
        adapter_cost=diag["class_distances"][0],
        adapter_margin=scores[0].item(),
    )


def run(repo, data):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        nccl.unpack(nccl.CACHE, Path(tmp))
        sys.path.insert(0, tmp)
        try:
            return dict(
                glfc=rate_trace(repo),
                nccl=nccl.REV,
                refed=replay(data),
                rc_fcl=drift_check(),
                **domain_checks(),
            )
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(".working/rel_glfc"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.repo, args.data), indent=2))

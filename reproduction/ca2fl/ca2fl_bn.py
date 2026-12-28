"""Paired evaluation sensitivity only. Requires access to pooled training inputs."""

import copy

import torch
from torch import nn


@torch.no_grad()
def probe(model, train_x, test_x, test_y):
    # Freeze the entire trained model and operate on a separate copy. No optimizer.
    diagnostic = copy.deepcopy(model)
    device = next(diagnostic.parameters()).device
    diagnostic.eval()
    buffers = []
    for layer in diagnostic.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
            buffers.append(layer)
    # Fixed unlabeled calibration data. Same IDs and order for all five rounds and both splits.
    ids = torch.randperm(len(train_x), generator=torch.Generator().manual_seed(0))[
        :5000
    ]
    for group in ids.split(100):
        diagnostic(train_x[group].to(device))
    assert buffers and all(int(b.num_batches_tracked) == 50 for b in buffers)
    diagnostic.eval()
    assert all(
        torch.equal(a, b)
        for a, b in zip(model.parameters(), diagnostic.parameters(), strict=True)
    )
    predictions = torch.cat([diagnostic(t.to(device)).cpu() for t in test_x.split(100)])
    assert torch.isfinite(predictions).all()
    return {
        "training_examples": len(ids),
        "pooled_train_bn_correct": int((predictions.argmax(1) == test_y).sum()),
    }

"""Independent SGD reference for the isolated FedAvg paper reconstruction."""

import hashlib
import unittest

import torch
from torch import nn

from reproduction.mnist.fedavg_mnist import (
    average,
    count,
    crossing,
    initialize,
    schedule,
)
from reproduction.mnist.report_mnist import PUBLISHED, read, summarize


class FedAvgPaperTest(unittest.TestCase):
    def test_published_draw_hashes_and_rate_grid(self):
        data = read(PUBLISHED)
        summarize(data)
        for run in data["runs"]:
            cfg = run["settings"]
            expected = {}
            h = hashlib.sha256()
            draws = schedule(cfg["seed"], cfg["clients"], cfg["max_rounds"])
            for i, (clients, ids) in enumerate(draws, 1):
                h.update(clients.numpy().astype("<i8").tobytes())
                h.update(ids.numpy().astype("<i8").tobytes())
                expected[i] = h.hexdigest()
            for row in run["rates"]:
                steps = len(row["correct"]) - 1 + int(row["reason"] == "nonfinite")
                self.assertEqual(expected[steps], row["draws"])

    def test_reject_impossible_count(self):
        data = read(PUBLISHED)
        data["runs"][0]["rates"][0]["correct"][1] = 10001
        with self.assertRaises(AssertionError):
            summarize(data)

    def test_interpolation_uses_previous_peak(self):
        self.assertAlmostEqual(crossing([9400, 9680, 9580, 9720]), 2.5)
        self.assertIsNone(crossing([9500, 9680]))
        self.assertEqual(crossing([0, 9700]), 1.0)

    def test_partition_and_one_local_epoch(self):
        clients, ids = next(schedule(0, 100, 1))
        self.assertEqual(len(clients.unique()), 100)
        self.assertEqual(ids.shape, (100, 60, 10))
        self.assertTrue(torch.equal(ids.flatten().sort().values, torch.arange(60000)))
        repeats = {}
        for sampled, rows in schedule(0, 10, 5):
            self.assertEqual(len(sampled.unique()), 10)
            for key, batch in zip(sampled.tolist(), rows, strict=True):
                permuted = batch.flatten().sort().values
                self.assertTrue(
                    torch.equal(repeats.setdefault(key, permuted), permuted)
                )

    def test_full_round_against_sequential_autograd(self):
        params = [p.double() for p in initialize(3)]
        x = torch.randn(2, 60, 10, 784, dtype=torch.float64)
        y = torch.randint(10, (2, 60, 10))
        result = average(params, x, y, 0.03)
        locals_ = []
        for images, labels in zip(x, y, strict=True):
            model = nn.Sequential(
                nn.Linear(784, 200),
                nn.ReLU(),
                nn.Linear(200, 200),
                nn.ReLU(),
                nn.Linear(200, 10),
            ).double()
            with torch.no_grad():
                for p, v in zip(model.parameters(), params, strict=True):
                    p.copy_(v.t())
            optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
            for batch, truth in zip(images, labels, strict=True):
                optimizer.zero_grad()
                nn.functional.cross_entropy(model(batch), truth).backward()
                optimizer.step()
            locals_.append([v.detach().t().clone() for v in model.parameters()])
        with torch.no_grad():
            for p, pair, v in zip(
                model.parameters(), zip(*locals_, strict=True), result, strict=True
            ):
                expected = torch.stack(pair).mean(0)
                torch.testing.assert_close(v, expected, atol=1e-10, rtol=1e-10)
                p.copy_(expected.t())
            expected_correct = (model(x.flatten(0, 2)).argmax(1) == y.flatten()).sum()
            self.assertEqual(
                count(result, x.flatten(0, 2), y.flatten()), expected_correct.item()
            )

"""Independent checks for the CA²FL reconstruction."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reproduction.ca2fl import Calibration, last_five, partition, pooled_step, schedule


class CalibrationTests(unittest.TestCase):
    def test_accuracy_window(self):
        rows = [{"correct": k} for k in (0, 58, 59, 60, 61, 62)]
        result = last_five(rows, 100)
        self.assertEqual(result["last_five_top1_percent"], 60)
        self.assertAlmostEqual(result["last_five_population_sd_pp"], 2**0.5)
        self.assertAlmostEqual(result["last_five_sample_sd_pp"], 2.5**0.5)
        with self.assertRaises(ValueError):
            last_five(rows[-4:], 100)
        with self.assertRaises(ValueError):
            last_five(rows, 60)

    def test_cache_replacement(self):
        cache = Calibration(4)
        delta = torch.tensor([4.0])
        first = cache.apply([(0, delta), (2, torch.tensor([2.0]))])
        self.assertEqual(first.item(), 3)
        delta.zero_()
        # Pre-buffer mean 6/4 plus mean of (1-4) and (5-0).
        second = cache.apply([(0, torch.tensor([1.0])), (1, torch.tensor([5.0]))])
        self.assertEqual(second.item(), 2.5)
        self.assertEqual(cache.total.item(), 8)
        self.assertEqual(cache.apply([(1, torch.tensor([5.0]))]).item(), 2)

    def test_bad_buffer_does_not_replace_clients(self):
        cache = Calibration(3)
        cache.apply([(1, torch.tensor([4.0]))])
        for client, value in [(0, 2.0), (2, float("nan")), (3, 1.0)]:
            with self.assertRaises(ValueError):
                cache.apply([(0, torch.tensor([1.0])), (client, torch.tensor([value]))])
            self.assertEqual(set(cache.cache), {1})
            self.assertEqual(cache.total.item(), 4)

    def test_pooled_sgd_with_short_last_batch(self):
        gen = torch.Generator().manual_seed(77)
        x = torch.randn(57, 8, dtype=torch.double, generator=gen)
        y = torch.randint(0, 5, (57,), generator=gen)
        base = torch.randn(8, 5, dtype=torch.double, generator=gen)
        actual = pooled_step(
            base, x, y, torch.arange(57), torch.Generator().manual_seed(9)
        )
        w = base.clone().requires_grad_()
        opt = torch.optim.SGD([w], lr=0.01, momentum=0.9, weight_decay=1e-4)
        order = torch.Generator().manual_seed(9)
        for _ in range(2):
            for batch in torch.randperm(57, generator=order).split(50):
                opt.zero_grad()
                F.cross_entropy(x[batch] @ w, y[batch]).backward()
                opt.step()
        torch.testing.assert_close(actual, w.detach() - base, atol=1e-14, rtol=1e-12)

    def test_partition(self):
        labels = np.arange(50000) % 100
        for alpha in (0.1, 0.01):
            groups, _ = partition(labels, alpha, 0)
            self.assertEqual(len(groups), 100)
            self.assertTrue(all(len(group) > 0 for group in groups))
            torch.testing.assert_close(
                torch.cat(groups).sort().values, torch.arange(50000)
            )

    def test_saved_schedule(self):
        plan = list(schedule(0, 500))
        self.assertEqual(len(plan), 500)
        for r, events in enumerate(plan):
            self.assertEqual(len(events), 10)
            self.assertEqual(len({c for c, _ in events}), 10)
            self.assertTrue(all(0 <= v <= r and 0 <= c < 100 for c, v in events))
        records = (
            Path(__file__).resolve().parents[1] / "reproduction" / "ca2fl_checks.json"
        )
        stored = json.loads(records.read_bytes())
        self.assertEqual([s["pooled"]["alpha"] for s in stored], [0.1, 0.01])
        digest = hashlib.sha256(json.dumps(plan).encode()).hexdigest()
        for item in stored:
            row = item["pooled"]
            self.assertEqual(row["events_sha256"], digest)
            self.assertIsNone(row["last_five_top1_percent"])
            self.assertEqual(row["test_images"], 0)
            self.assertFalse(row["paper_match_certified"])
            self.assertLess(row["max_reference_error"], 1e-6)
            self.assertEqual(
                item["resnet18_first_client_only"]["client"], plan[0][0][0]
            )

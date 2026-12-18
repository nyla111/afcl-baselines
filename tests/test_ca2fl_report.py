"""Reject partial, stale or incorrectly summarized CA²FL outputs."""

import json
import statistics
import unittest

import torch
from torch import nn

from reproduction.ca2fl.ca2fl import schedule
from reproduction.ca2fl.ca2fl_bn import probe
from reproduction.ca2fl.report_ca2fl import HERE, summarize


class EvidenceTest(unittest.TestCase):
    def test_paired_differences_use_replayed_controls(self):
        observations = json.loads((HERE / "ca2fl_full.json").read_bytes())
        pairs = json.loads((HERE / "ca2fl_paired.json").read_bytes())
        for first, pair in zip(observations, pairs, strict=True):
            self.assertEqual(first["alpha"], pair["alpha"])
            self.assertEqual(first["last_five_top1_percent"], pair["original_percent"])
            control = pair["replay_correct_counts"]
            calibrated = pair["diagnostic_correct_counts"]
            self.assertEqual(len(control), 5)
            differences = [
                (b - a) / 100 for a, b in zip(control, calibrated, strict=True)
            ]
            self.assertEqual(differences, pair["paired_differences_pp"])
            self.assertAlmostEqual(
                statistics.mean(differences), pair["paired_mean_difference_pp"]
            )
            self.assertAlmostEqual(
                statistics.mean(control) / 100, pair["replay_percent"]
            )
            self.assertAlmostEqual(
                statistics.mean(calibrated) / 100, pair["diagnostic_percent"]
            )
            self.assertAlmostEqual(
                pair["diagnostic_percent"] - first["paper_percent"],
                pair["diagnostic_minus_paper_pp"],
            )
            self.assertFalse(pair["paper_match_certified"])

    def test_published_counts(self):
        runs = json.loads((HERE / "ca2fl_full.json").read_bytes())
        self.assertEqual([row["alpha"] for row in runs], [0.1, 0.01])
        for row in runs:
            values = [
                100.0 * v / row["test_images"] for v in row["correct_counts_496_to_500"]
            ]
            self.assertEqual(len(values), 5)
            self.assertEqual(row["rounds"], 500)
            self.assertEqual(row["updates"], 5000)
            self.assertAlmostEqual(
                statistics.mean(values), row["last_five_top1_percent"]
            )
            self.assertAlmostEqual(
                statistics.pstdev(values), row["last_five_population_sd_pp"]
            )
            self.assertAlmostEqual(
                statistics.stdev(values), row["last_five_sample_sd_pp"]
            )
            self.assertAlmostEqual(
                statistics.mean(values) - row["paper_percent"], row["gap_pp"]
            )
            self.assertFalse(row["paper_match_certified"])

    def test_probe_leaves_original_model_intact(self):
        net = nn.Sequential(nn.BatchNorm2d(1), nn.Flatten(), nn.Linear(4, 2)).eval()
        before = {k: v.clone() for k, v in net.state_dict().items()}
        rng = torch.random.get_rng_state()
        x = torch.arange(20000, dtype=torch.float32).view(5000, 1, 2, 2)
        result = probe(net, x, x[:100], torch.ones(100, dtype=torch.long))
        self.assertTrue(0 <= result["pooled_train_bn_correct"] <= 100)
        self.assertTrue(
            all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
        )
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(all(not m.training for m in net.modules()))


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.meta = json.loads((HERE / "ca2fl_checks.json").read_bytes())[0]["pooled"]
        self.initial = json.loads((HERE / "ca2fl_round1.json").read_bytes())[0]
        plan = json.loads(json.dumps(list(schedule(0, 500))))
        remaining = self.meta["example_visits"] - self.initial["images"]
        per_round, extra = divmod(remaining // 2, 499)
        self.trace = [
            {
                "events": events,
                "round": r,
                "norm": 1.0,
                "images": 2 * (per_round + int(r <= extra + 1)),
            }
            for r, events in enumerate(plan, 1)
        ]
        self.trace[0].update(
            images=self.initial["images"], norm=self.initial["update_norm"]
        )
        for i in range(5):
            self.trace[495 + i]["correct"] = 5800 + 100 * i
        self.run = {
            "summary": {
                **self.meta,
                "model": "resnet18",
                "test_images": 10000,
                "last_five_top1_percent": 60.0,
                "last_five_sample_sd_pp": 2.5**0.5,
                "last_five_population_sd_pp": 2**0.5,
                "segments": [],
            },
            "trace": self.trace,
        }

    def test_mean_and_difference(self):
        report = summarize(self.run, self.meta, self.initial)
        self.assertEqual(report["gap_pp"], 0.5)
        self.assertFalse(report["paper_match_certified"])

    def test_reject_wrong_pull(self):
        self.trace[17]["events"][0][1] += 1
        with self.assertRaises(ValueError):
            summarize(self.run, self.meta, self.initial)

    def test_reject_early_evaluation(self):
        self.trace[494]["correct"] = 0
        with self.assertRaises(ValueError):
            summarize(self.run, self.meta, self.initial)

    def test_reject_altered_count(self):
        self.trace[-1]["correct"] -= 1
        with self.assertRaises(ValueError):
            summarize(self.run, self.meta, self.initial)

    def test_reject_incomplete_run(self):
        self.trace.pop()
        with self.assertRaises(ValueError):
            summarize(self.run, self.meta, self.initial)

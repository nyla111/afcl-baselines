"""Reject partial, stale or incorrectly summarized CA²FL outputs."""

import json
import unittest

from reproduction.ca2fl import schedule
from reproduction.report_ca2fl import HERE, summarize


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

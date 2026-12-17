import json
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reproduction import protocol_checks as checks
from reproduction import special_pacs as pacs
from reproduction.build_special import build


class PaperProtocols(unittest.TestCase):
    def test_denominators(self):
        report = checks.denominator_check()
        self.assertEqual(report["minimum_total"], 8085)
        self.assertTrue(checks.possible([3333, 6667], 1))
        self.assertFalse(checks.possible([5000], 1))
        self.assertTrue(checks.possible([5000], 2))

    def test_summary(self):
        data = json.loads(
            Path(checks.__file__).with_suffix(".json").read_text(encoding="utf8")
        )
        self.assertEqual(data["special"]["vlcs"], checks.denominator_check())
        glfc = data["glfc"]
        observed = [lr for lr, n in glfc["rates_and_epoch_counts"] for _ in range(n)]
        reference = [2.0] * 100 + [0.4] * 50 + [0.08] * 30 + [0.016] * 20
        self.assertEqual(
            glfc["differing_epochs"],
            10 * sum(a != b for a, b in zip(observed, reference, strict=True)),
        )
        replay = data["refed"]
        self.assertEqual(len(set(replay["adapter"]) & set(replay["equations_4_5"])), 16)
        self.assertNotIn(16, replay["changed_capacities"])
        self.assertEqual(len(replay["changed_capacities"]), 22)
        rc = data["rc_fcl"]
        self.assertAlmostEqual(rc["printed_objective"], 0.38 + 0.05 * np.log(2))
        self.assertGreater(rc["printed_margin"], 0)
        self.assertEqual(rc["adapter_margin"], 0)

    def test_partition(self):
        domains = np.repeat(pacs.DOMAINS, 700)
        labels = np.arange(len(domains)) % 7
        for seed in pacs.SEEDS:
            parts = list(pacs.partition(labels, domains, seed))
            self.assertEqual(parts, list(pacs.partition(labels, domains, seed)))
            for domain, (groups, test) in zip(pacs.DOMAINS, parts, strict=True):
                self.assertEqual(len(groups), 8)
                self.assertEqual(len(test), 140)
                self.assertTrue(all(groups))
                combined = test + [i for group in groups for i in group]
                self.assertEqual(
                    sorted(combined), np.flatnonzero(domains == domain).tolist()
                )

    def test_proximal_update(self):
        model = nn.BatchNorm1d(2)
        anchor = {k: v.detach().clone() for k, v in model.named_parameters()}
        mean = {k: torch.full_like(v, 3) for k, v in model.state_dict().items()}
        pacs.combine(model, mean, anchor, 1)
        self.assertEqual(model.weight.tolist(), [3.0, 3.0])
        model.weight.data.fill_(2.0)
        pacs.combine(model, mean, anchor, 2)
        self.assertAlmostEqual(
            float(model.weight.detach()[0]), (2.5 + 0.05) / 1.05, places=6
        )
        self.assertEqual(model.running_mean.tolist(), [3.0, 3.0])
        self.assertEqual(model.num_batches_tracked.item(), 3)
        self.assertEqual(anchor["weight"].tolist(), [1.0, 1.0])

    def test_acc_bwt(self):
        counts = [
            [[8, 10]],
            [[6, 10], [1, 2]],
            [[5, 10], [1, 2], [3, 4]],
            [[4, 10], [1, 2], [2, 4], [1, 1]],
        ]
        acc, bwt = pacs.metrics(counts)
        self.assertAlmostEqual(acc, 60.0)
        self.assertAlmostEqual(bwt, -65 / 3)
        with self.assertRaises(ValueError):
            pacs.metrics(counts[:-1])
        counts[-1][0] = [4, 11]
        with self.assertRaises(ValueError):
            pacs.metrics(counts)

    def test_notebook(self):
        cell = build()["cells"][-1]
        self.assertIn(pacs.SHA, "".join(cell["source"]))
        self.assertEqual(cell["outputs"], [])

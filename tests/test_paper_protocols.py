import json
import random
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reproduction.diagnostics import protocol_checks as checks
from reproduction.special import report_special as report
from reproduction.special import special_pacs as pacs
from reproduction.special.build_special import build


class PaperProtocols(unittest.TestCase):
    def test_glfc_export(self):
        path = Path(checks.__file__).with_name("glfc_gpu.json")
        result = json.loads(path.read_bytes())
        self.assertEqual(result["revision"], checks.REV)
        for row, seed in zip(result["native"], (2021, 2022, 2023), strict=True):
            rng = random.Random(seed)
            self.assertEqual(row["seed"], seed)
            self.assertEqual(row["clients"], rng.sample(range(30), 10))
            self.assertTrue(row["loader"])
            self.assertIn("broadcast", row["error"])
            self.assertEqual((row["rounds"], row["exit"]), (0, 1))
            if seed == 2021:
                probe = result["diagnostic_2021"]
                self.assertEqual(probe["classes"], rng.sample(range(10), 6))
                self.assertEqual(probe["samples"], 3000 * probe["epochs"])
                self.assertEqual(probe["batches"], 24 * probe["epochs"])
                self.assertTrue(probe["finite"])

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

    def test_independent_report(self):
        rows = []
        for seed in pacs.SEEDS:
            rng = random.Random(seed)
            tasks = []
            counts = []
            for i, (domain, size, n) in enumerate(
                zip(pacs.DOMAINS, report.SIZES, report.TEST, strict=True)
            ):
                tasks.append(
                    dict(
                        domain=domain,
                        train_sizes=[1] * 7 + [size - n - 7],
                        test_size=n,
                        selected=[rng.sample(range(8), 4) for _ in range(30)],
                    )
                )
                counts.append(
                    [
                        [m if i == j else 0, m]
                        for j, m in enumerate(report.TEST[: i + 1])
                    ]
                )
            rows.append(
                dict(
                    seed=seed,
                    sha256=pacs.SHA,
                    tasks=tasks,
                    counts=counts,
                    acc_bwt=[25.0, -100.0],
                )
            )
        result = report.summarize(rows)
        self.assertEqual(result["runs"][0]["client_updates"], 480)
        self.assertEqual(result["bwt"]["mean"], -100.0)
        self.assertEqual(result["first_three_at_acquisition"]["mean"], 100.0)
        self.assertAlmostEqual(
            result["first_three_at_acquisition"]["implied_paper"], 55.89
        )
        self.assertEqual(result["domains"]["art_painting"]["final"], 100.0)
        rows[0]["acc_bwt"][0] = 0
        with self.assertRaises(ValueError):
            report.summarize(rows)
        rows[0]["acc_bwt"][0] = 25
        rows[1]["tasks"][1]["selected"].pop()
        with self.assertRaises(ValueError):
            report.summarize(rows)

    def test_printed_observations(self):
        path = Path(report.__file__).with_name("special_log.json")
        observations = json.loads(path.read_bytes())["observations"]
        rows = report.check_observations(observations)
        self.assertAlmostEqual(rows[0]["acc"], 24.4290087376)
        self.assertAlmostEqual(rows[1]["bwt"], -9.629426298)
        self.assertAlmostEqual(rows[2]["acc"], 27.4707756072)
        observations[2]["counts"] = observations[2]["counts"][:1]
        with self.assertRaises(ValueError):
            report.check_observations(observations)
        del observations[2]["acc_bwt"]
        self.assertNotIn("acc", report.check_observations(observations)[2])

    def test_pacs_exports(self):
        path = Path(report.__file__).with_name("special_pacs.json")
        rows = json.loads(path.read_bytes())
        events = json.loads(path.with_name("special_log.json").read_bytes())[
            "observations"
        ]
        for row, event in zip(rows, events, strict=True):
            self.assertEqual({key: row[key] for key in event}, event)
        result = report.summarize(rows)
        self.assertEqual(sum(r["client_updates"] for r in result["runs"]), 1440)
        self.assertAlmostEqual(result["acc"]["mean"], 25.3058590361)
        self.assertAlmostEqual(result["bwt"]["mean"], -10.4463231006)

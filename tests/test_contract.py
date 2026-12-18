import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from afcl.__main__ import registry
from baselines.nccl import check, run
from core.evaluation.accuracy import paired_scores
from core.scheduler import audit_events


class TestContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(
            buffer_size=2,
            client_num_in_total=2,
            num_tasks=2,
            max_delay=2,
            max_staleness=0,
            memory_size=2,
        )
        self.cover = dict(
            task_arrival=[[0, 2], [0, 3]],
            dispatch_counts=[[1, 1], [1, 0]],
            accepted_counts=[[1, 1], [1, 0]],
        )
        self.events = []
        for j, (client, task, send, receive, pull, before, after) in enumerate(
            [(0, 0, 0, 1, 0, 0, 0), (1, 0, 0, 2, 0, 0, 1), (0, 1, 2, 3, 1, 1, 1)]
        ):
            self.events.append(
                dict(
                    client=client,
                    task=task,
                    job_id=j,
                    dispatch_round=send,
                    round=receive,
                    task_arrival_round=self.cover["task_arrival"][client][task],
                    base_version=pull,
                    arrival_version=before,
                    staleness=before - pull,
                    accepted=True,
                    aggregated=after > before,
                    version=after,
                    current_samples=5,
                    replay_samples=0,
                )
            )

    def test_terminal_flush(self):
        trace = audit_events(self.events, self.cfg, self.cover, 2)
        self.assertEqual(trace["final_partial_buffers"], {"1": 1})
        self.assertEqual(trace["covered_pairs"], 3)
        self.assertEqual(trace["pairs"], 4)

    def test_missing_drain(self):
        with self.assertRaises(ValueError):
            audit_events(self.events, self.cfg, self.cover, 1)

    def test_corrupted_trace(self):
        for key, val in [
            ("job_id", 0),
            ("accepted", False),
            ("version", 3),
            ("arrival_version", 0),
            ("base_version", 0),
            ("staleness", 1),
            ("aggregated", True),
            ("dispatch_round", 0),
            ("task", 0),
            ("client", 4),
            ("replay_samples", 10),
        ]:
            trace = copy.deepcopy(self.events)
            trace[-1][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit_events(trace, self.cfg, self.cover, 2)

    def test_false_coverage(self):
        self.cover["accepted_counts"][0][1] = 0
        with self.assertRaises(ValueError):
            audit_events(self.events, self.cfg, self.cover, 2)

    def test_three_masks(self):
        r = paired_scores(
            [[1, 0, 2, 3], [0, 0, 1, 2]], [0, 2], [0, 1], [[0, 1], [2], [3]], [0, 1]
        )
        self.assertEqual(
            [r[k]["micro"] for k in ("task_aware", "released_classes", "global_head")],
            [1, 0.5, 0],
        )

    def test_tie_uses_global_order(self):
        r = paired_scores([[0, 1, 1]], [1], [0], [[2, 1]], [0])
        self.assertEqual(r["task_aware"]["micro"], 1)

    def test_illegal_masks(self):
        for label, seen in [(0, []), (1, [0]), (-1, [0]), (0, [1])]:
            with self.assertRaises(ValueError):
                paired_scores([[2, 1]], [label], [0], [[0], [1]], seen)

    def test_registry(self):
        reg = registry()
        self.assertEqual(reg["fedavg"]["args"], ["--memory_size", "0"])
        self.assertNotIn("args", reg["fedavg-replay"])
        self.assertNotIn("nccl_id", reg["fedbuff"])
        self.assertNotEqual(reg["c2afcl"]["protocol"], reg["rc-fcl"]["protocol"])

    def test_catalog_cannot_run(self):
        with self.assertRaisesRegex(ValueError, "Catalog-only"):
            run(registry()["fedbuff"], 0, Path("unused"))

    def test_bad_zip(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "wrong.zip"
            bad.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                check(bad)

import importlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from afcl import runner
from afcl.__main__ import registry


class RunnerTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dest = Path(work.name) / "trial"
        self.cfg = self.dest.parent / "example.json"
        self.rows = registry()
        self.row = self.rows["fedavg-static"]
        self.cfg.write_text('{"method":"fedavg-static","parameters":{"rounds":1}}')

    def test_examples_are_registered(self):
        for entry in self.rows.values():
            if entry.get("adapter"):
                module = importlib.import_module("baselines." + entry["adapter"])
                self.assertTrue(callable(module.run))
                example = (
                    Path(__file__).resolve().parents[1]
                    / "configs"
                    / "examples"
                    / (entry["id"] + ".json")
                )
                runner.read_config(example, entry["id"])

    def test_config_launch(self):
        with patch(
            "baselines.fedavg_static.adapter.run", return_value={"score": 0.4}
        ) as fn:
            runner.launch(self.row, 42, self.dest, self.cfg)
            fn.assert_called_once_with({"rounds": 1}, 42, self.dest / "artifacts")
            result = runner.check(self.dest, self.rows)
            self.assertEqual(result["summary"]["score"], 0.4)
            self.assertFalse(
                json.loads((self.dest / "launch.json").read_bytes())["paper_reproduced"]
            )
            with self.assertRaises(FileExistsError):
                runner.launch(self.row, 42, self.dest, self.cfg)
            fn.assert_called_once()
        for name in ("config.json", "summary.json"):
            f = self.dest / name
            original = f.read_bytes()
            f.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "Changed"):
                runner.check(self.dest, self.rows)
            f.write_bytes(original)

    def test_failure_is_preserved(self):
        with (
            patch(
                "baselines.fedavg_static.adapter.run",
                side_effect=RuntimeError("stopped"),
            ),
            self.assertRaises(RuntimeError),
        ):
            runner.launch(self.row, 0, self.dest, self.cfg)
        with self.assertRaisesRegex(ValueError, "Failed run"):
            runner.check(self.dest, self.rows)

    def test_invalid_config_and_mode(self):
        for seed in (-1, 2**32):
            with self.assertRaises(ValueError):
                runner.launch(self.row, seed, self.dest, self.cfg)
        with self.assertRaisesRegex(ValueError, "requires --config"):
            runner.launch(self.rows["ca2fl"], 0, self.dest)
        with self.assertRaisesRegex(ValueError, "No config adapter"):
            runner.launch(self.rows["c2afcl"], 0, self.dest, self.cfg)
        for raw in (
            '{"method":"ca2fl","parameters":{}}',
            '{"method":"fedavg-static","parameters":[]}',
            '{"method":"fedavg-static","parameters":{},"adapter":"bad"}',
        ):
            self.cfg.write_text(raw)
            with self.assertRaises(ValueError):
                runner.launch(self.row, 0, self.dest, self.cfg)
        self.assertFalse(self.dest.exists())

    def test_smoke_route(self):
        with patch.object(runner.nccl, "run") as smoke:
            runner.launch(self.row, 2, self.dest)
            smoke.assert_called_once_with(self.row, 2, self.dest)

"""FedBuff: the 16 semantic checks from the original reproduction, plus the adapter contract."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FedBuffTests(unittest.TestCase):
    def test_semantics_against_flsim(self):
        # Model size, WEIGHTED_SUM buffer, server momentum, FedAsync mixing, LR-Norm,
        # Dirichlet split, async concurrency/staleness, every algorithm end to end.
        done = subprocess.run(
            [sys.executable, "-m", "baselines.fedbuff.check_semantics"],
            cwd=ROOT, capture_output=True, text=True, timeout=900,
        )
        self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-2000:])
        self.assertIn("all 16 checks passed", done.stdout)

    def test_adapter_rejects_unknown_option(self):
        from baselines.fedbuff import adapter
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            adapter.run({"algo": "fedbuff", "learning_rate": 1}, 0, Path(tmp))

    def test_example_config_is_cpu_and_fake(self):
        cfg = json.loads((ROOT / "configs/examples/fedbuff.json").read_text())
        self.assertEqual(cfg["method"], "fedbuff")
        self.assertEqual(cfg["parameters"]["dataset"], "fake")


if __name__ == "__main__":
    unittest.main()

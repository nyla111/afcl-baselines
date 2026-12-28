"""FedBuff: the 16 semantic checks from the original reproduction, plus the adapter contract."""

import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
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

    def test_adapter_requires_method_settings(self):
        from baselines.fedbuff import adapter
        complete = {"algo": "fedasync", "eta_l": 0.1, "eta_g": 0.1, "lr_norm": 1}
        cases = [(complete, key) for key in ("eta_l", "eta_g", "lr_norm")]
        cases += [(dict(complete, algo="fedavgm", beta=0.9), "beta"),
                  (dict(complete, algo="fedprox", mu=0.001), "mu")]
        for config, key in cases:
            config = {k: v for k, v in config.items() if k != key}
            with self.subTest(algo=config["algo"], missing=key), \
                    tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, key):
                adapter.run(config, 0, Path(tmp))

    def test_adapter_rejects_diverged_run(self):
        from baselines.fedbuff import adapter
        config = {"algo": "fedasync", "dataset": "fake", "n_clients": 500, "concurrency": 100,
                  "eta_l": 1.95e-4, "eta_g": 40.9, "lr_norm": True, "max_trips": 500}
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "diverged"):
            adapter.run(config, 0, Path(tmp))

    def test_sweep_without_lr_norm(self):
        # The README command must launch the 12 baseline runs with LR-Norm off.
        from baselines.fedbuff import run_all
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run(
                [sys.executable, run_all.__file__, "--phase", "1", "--algos", "fedasync",
                 "fedavgm", "fedavg", "fedprox", "--lr_norm", "0", "--dry"],
                cwd=tmp, capture_output=True, text=True,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("12 runs to do", done.stdout)
            self.assertTrue((Path(tmp) / "results_nolrn").is_dir())
        args = Namespace(data_root="data", out="o", device="cpu", threads=1, max_trips=1, lr_norm=0)
        argv = run_all.to_argv(run_all.cfg("fedasync", 0), args)
        self.assertEqual(argv[argv.index("--lr_norm") + 1], "0")

    def test_example_config_is_cpu_and_fake(self):
        cfg = json.loads((ROOT / "configs/examples/fedbuff.json").read_text())
        self.assertEqual(cfg["method"], "fedbuff")
        self.assertEqual(cfg["parameters"]["dataset"], "fake")


if __name__ == "__main__":
    unittest.main()

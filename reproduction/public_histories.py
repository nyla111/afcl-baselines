"""Recalculate logged thresholds from public, pinned CIFAR-10 runs. No training."""

import argparse
import json
import urllib.request
from hashlib import sha1
from pathlib import Path
from statistics import mean

REV = "24028555eb12dc03b225664dc7eb1c50231ecb20"
BASE = (
    f"https://raw.githubusercontent.com/vumaikhanh/FedBuff-Reproduce/{REV}/results_v2/"
)
PINS = {
    "fedbuff_K1_C1000_etal0.000195_etag40.9_b0_mu0_s0.json": "6978ffd17d4a9a9cee56acaa61bcc4b6e01b4ecc",
    "fedbuff_K1_C1000_etal0.000195_etag40.9_b0_mu0_s1.json": "a5ef227a450ba66242acd1bb9c87d6257ab2713e",
    "fedbuff_K1_C1000_etal0.000195_etag40.9_b0_mu0_s2.json": "9776ec8fc92fda7c79508e9cc19931a89fa38bc4",
    "fedbuff_K10_C1000_etal0.000195_etag40.9_b0_mu0_s0.json": "1323fe75d1e6234af6a9b85f4c6c18fe60e5d833",
    "fedbuff_K10_C1000_etal0.000195_etag40.9_b0_mu0_s1.json": "3d73e9e1ca84871c001a3bf17c5b4c50f74a8a6e",
    "fedbuff_K10_C1000_etal0.000195_etag40.9_b0_mu0_s2.json": "95946e8cabc672e4189ee8ea6b3991eac29f93e9",
    "fedbuff_K100_C1000_etal0.000195_etag40.9_b0_mu0_s0.json": "be97eae5db15f7b9238d7e1ec8dedf05ddce4794",
    "fedbuff_K100_C1000_etal0.000195_etag40.9_b0_mu0_s1.json": "e69e309e924ac84eb3a410f36914b176d0914470",
    "fedbuff_K100_C1000_etal0.000195_etag40.9_b0_mu0_s2.json": "c06a029cbfe2d83771d2f9c293ab1b04ca4c00c0",
    "fedasync_C1000_etal100_etag6.4e-05_b0_mu0_s0.json": "0c76d79fdc4f500ff212256e5998e00143ae1bf6",
    "fedasync_C1000_etal100_etag6.4e-05_b0_mu0_s1.json": "529c651feab8dea1aaaa57955df81cf2e68fcb27",
    "fedasync_C1000_etal100_etag6.4e-05_b0_mu0_s2.json": "ce4d72c436c84aaab666e675da5076f5b67936c9",
}


def audit(cache):
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, pin in PINS.items():
        path = cache / name
        if path.exists():
            raw = path.read_bytes()
        else:
            with urllib.request.urlopen(BASE + name, timeout=25) as resp:
                raw = resp.read()
        if sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != pin:
            raise ValueError(f"Git blob mismatch for {name}")
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        data = json.loads(raw)
        assert data["dataset"] == "cifar10" and data["split_seed"] == 0
        assert (data["n_clients"], data["concurrency"], data["alpha"]) == (
            5000,
            1000,
            0.1,
        )
        assert (data["target"], data["eval_every"]) == (0.6, 5000)
        # FedAsync ignores the buffer-size field in the common argument parser.
        key = "FedAsync" if data["algo"] == "fedasync" else f"FedBuff K={data['K']}"
        first = next(trips for trips, _, acc in data["history"] if acc >= 0.6)
        assert first == data["trips_to_target"]
        results.setdefault(key, {})[data["seed"]] = first / 1000
    targets = json.loads(
        (
            Path(__file__).resolve().parents[1] / "configs/paper/fedbuff.json"
        ).read_bytes()
    )["target_by_K"]
    rows = []
    for method, values in results.items():
        assert sorted(values) == [0, 1, 2]
        target = 73.3 if method == "FedAsync" else targets[method.split("=")[1]][0]
        average = mean(values.values())
        rows.append(
            {
                "method": method,
                "paper": target,
                "logged": [values[s] for s in range(3)],
                "mean": round(average, 4),
                "difference": round(average - target, 4),
                "relative_percent": round(100 * (average / target - 1), 2),
            }
        )
    return {
        "source": REV,
        "unit": "thousand completed client trips to first logged 60%",
        "status": "External histories only. Validation split unconfirmed.",
        "rows": rows,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the verification script with Python assertions enabled")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path(".working/public_histories"))
    args = ap.parse_args()
    print(json.dumps(audit(args.cache), indent=2))

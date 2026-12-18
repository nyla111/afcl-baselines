"""Verify original round-one Colab checkpoints locally without publishing weights."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from reproduction.ca2fl.ca2fl import schedule

PINS = {
    "010": "1499f69d08f1a41839bc603852a6df301c60c160984dc018fa0cdd69c34208ac",
    "001": "a2d76ef20276fd591b11f36821f9e24b371dc08be1878776394edeb4c76d4db5",
}


def verify(path, key):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PINS[key]:
            raise ValueError("Unexpected checkpoint checksum")
    torch.set_num_threads(1)
    data = torch.load(path, weights_only=True, map_location="cpu")
    reference = Path(__file__).with_name("ca2fl_checks.json")
    prior = json.loads(reference.read_bytes())[int(key == "001")]["pooled"]
    p = data["protocol"]
    assert p["model"] == "resnet18" and p["version"] == 1
    for field in ("alpha", "seed", "rounds", "assignments_sha256", "events_sha256"):
        assert p[field] == prior[field]
    (first,) = data["trace"]
    events = next(schedule(0, 500))
    assert first["events"] == events and first["round"] == 1
    assert first["images"] == {"010": 9514, "001": 8902}[key]
    assert data["revisits"] == 0 and "correct" not in first
    assert set(data["cache"]) == {c for c, _ in events}
    assert data["state"].shape == (11220132,)
    assert torch.isfinite(data["state"]).all()
    total = torch.zeros_like(data["state"], dtype=torch.float64)
    norms = []
    for c, version in events:
        assert version == 0
        d = data["cache"][c]
        assert torch.isfinite(d).all()
        total += d
        norms.append(round(d.norm().item(), 6))
    assert torch.equal(total, data["total"])
    direction = (total / len(events)).float()
    assert torch.equal(data["history"][0] + direction, data["state"])
    return dict(
        protocol=p,
        images=first["images"],
        clients=[c for c, _ in events],
        client_norms=norms,
        update_norm=first["norm"],
        checkpoint_sha256=PINS[key],
        segments=data["segments"],
        round=1,
        test_evaluations=0,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--key", choices=list(PINS))
    args = parser.parse_args()
    checks = [
        verify(args.directory / f"ca2fl_{k}_r1.pt", k)
        for k in PINS
        if args.key in (None, k)
    ]
    print(json.dumps(checks, indent=2))
    if args.key is None:
        report = Path(__file__).with_name("ca2fl_round1.json")
        if report.exists():
            assert checks == json.loads(report.read_bytes())
        else:
            with report.open("x", encoding="utf8", newline="\n") as f:
                json.dump(checks, f, indent=2, allow_nan=False)
                f.write("\n")

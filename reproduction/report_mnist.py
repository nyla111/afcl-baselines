"""Bundle public round counts and verify paper-only metrics without loading any model."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
PUBLISHED = HERE / "mnist_iid.json"
# Exact pre-format script in commit 77186db2a0f55e6702740963e4e0bf6b486893ca.
RUN_SHA = "86e6803bff1f0fd43e75f80d20b1b61f2f5c3965b6ecef1250bc6ce2c48f36f7"
ORDER = [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5]


def read(p):
    return json.loads(p.read_bytes())


def hit(observations):
    # Independent implementation using exact integer counts on 10,000 test rows.
    index = next((i for i, n in enumerate(observations) if n >= 9700), None)
    if index is None:
        return None
    if index == 0:
        return 0.0
    previous = max(observations[:index])
    return index - 1 + (9700 - previous) / (observations[index] - previous)


def summarize(data):
    scores = []
    singles = []
    digest = hashlib.sha256(
        (HERE / "fedavg_mnist.py").read_text(encoding="utf8").encode()
    ).hexdigest()
    for seed, run in enumerate(data["runs"]):
        cfg = run["settings"]
        assert cfg["seed"] == seed and cfg["clients"] == 10 and cfg["max_rounds"] == 120
        assert cfg["indices"] == ORDER and cfg["script_sha256"] in {RUN_SHA, digest}
        assert cfg["script_sha256"] == data["runs"][0]["settings"]["script_sha256"]
        assert [r["index"] for r in run["rates"]] == ORDER
        envelope = []
        draws = {}
        for row in run["rates"]:
            curve = row["correct"]
            prior = hit(envelope)
            limit = 120 if prior is None else math.ceil(prior)
            assert row["limit"] == limit
            assert math.isclose(row["lr"], 0.1 * 10 ** (row["index"] / 6))
            assert all(type(c) is int and 0 <= c <= 10000 for c in curve)
            assert len(curve) <= limit + 1 and hit(curve) == row["first_crossing"]
            assert hit(curve[:-1]) is None and curve[0] == run["rates"][0]["correct"][0]
            assert row["reason"] in ("hit", "cap", "incumbent", "nonfinite")
            if row["reason"] == "hit":
                assert curve[-1] >= 9700
            elif row["reason"] != "nonfinite":
                assert len(curve) == limit + 1 and curve[-1] < 9700
            attempts = len(curve) - 1 + int(row["reason"] == "nonfinite")
            assert draws.setdefault(attempts, row["draws"]) == row["draws"]
            for i, n in enumerate(curve):
                if i >= len(envelope):
                    envelope.append(0)
                envelope[i] = max(n, envelope[i])
        score = hit(envelope)
        single = min(
            (r["first_crossing"], r["lr"])
            for r in run["rates"]
            if r["first_crossing"] is not None
        )
        assert score <= single[0] and math.ceil(score) == math.ceil(single[0])
        print(
            f"Seed {seed}   envelope {score:.4f}   fixed {single[0]:.4f} at {single[1]:.6g}"
        )
        scores.append(score)
        singles.append(single[0])
    assert len(scores) == 3
    ref = data["serial"]
    main = next(r for r in data["runs"][0]["rates"] if r["index"] == ref["index"])
    assert (
        ref["matched_draws"] == main["draws"]
        and ref["seed"] == 0
        and ref["lr"] == main["lr"]
    )
    assert ref["serial_crossing"] == hit(ref["correct"])
    assert ref["batched_crossing"] == hit(main["correct"])
    diff = [
        abs(a - b)
        for a, b in zip(
            ref["correct"][: len(main["correct"])], main["correct"], strict=True
        )
    ]
    assert ref["max_abs_count_difference"] == max(diff)
    assert ref["first_difference"] == next((i for i, n in enumerate(diff) if n), None)
    print(
        f"Mean {mean(scores):.4f}   sample SD {stdev(scores):.4f}   fixed mean {mean(singles):.4f}"
    )
    print(
        f"Table 1 gap {mean(scores) - 87:+.4f}   Appendix Table 4 gap {mean(scores) - 92:+.4f}"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the verification script with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build", type=Path, help="Parent of mnist_iid_0, mnist_iid_1 and mnist_iid_2"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.build:
        if not args.output:
            parser.error("--build requires a new --output file")
        rows = []
        for s in range(3):
            folder = args.build / f"mnist_iid_{s}"
            rows.append(
                {
                    "settings": read(folder / "settings.json"),
                    "rates": [read(folder / f"rate_{j}.json") for j in ORDER],
                }
            )
        bundle = {
            "runs": rows,
            "serial": read(args.build / "mnist_iid_0/serial_full_2.json"),
        }
        summarize(bundle)
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(bundle, out, indent=2, allow_nan=False)
            out.write("\n")
    else:
        summarize(read(args.output or PUBLISHED))

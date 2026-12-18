"""Check paired batch normalization diagnostics independently of the GPU notebook."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

from reproduction.ca2fl.report_ca2fl import HERE, read


def compare(original, replay):
    initial = read(original)
    current = read(replay)
    if (
        initial["alpha"] != current["alpha"]
        or current["segments"][-1]["start_round"] != 476
    ):
        raise ValueError("Expected a same-split resumption at round 476")
    first = json.loads(original.read_bytes())["trace"]
    second = json.loads(replay.read_bytes())["trace"]
    if first[:475] != second[:475]:
        raise ValueError("Checkpoint trace differs")
    if any("diagnostic" in row for row in second[:495]):
        raise ValueError("Early diagnostics")
    for a, b in zip(first, second, strict=True):
        if a["images"] != b["images"] or a["events"] != b["events"]:
            raise ValueError("Different schedule or work")
    diagnostic = []
    for row in second[-5:]:
        probe = row["diagnostic"]
        right = probe["pooled_train_bn_correct"]
        if (
            probe["training_examples"] != 5000
            or type(right) is not int
            or not 0 <= right <= 10000
        ):
            raise ValueError("Invalid paired evaluation")
        diagnostic.append(right)
    base = current["correct_counts_496_to_500"]
    delta = [(b - a) / 100 for a, b in zip(base, diagnostic, strict=True)]
    difference = [
        abs(b["norm"] - a["norm"])
        for a, b in zip(first[475:], second[475:], strict=True)
    ]
    return {
        "alpha": current["alpha"],
        "trace_file_sha256": current["trace_file_sha256"],
        "rounds_identical_before_replay": 475,
        "replayed_update_norm_exact_matches": difference.count(0),
        "max_absolute_update_norm_change": max(difference),
        "original_percent": initial["last_five_top1_percent"],
        "replay_correct_counts": base,
        "replay_percent": round(mean(base) / 100, 6),
        "diagnostic_correct_counts": diagnostic,
        "diagnostic_percent": round(mean(diagnostic) / 100, 6),
        "diagnostic_population_sd_pp": round(pstdev(diagnostic) / 100, 6),
        "paired_differences_pp": delta,
        "paired_mean_difference_pp": round(mean(delta), 6),
        "diagnostic_minus_paper_pp": round(
            mean(diagnostic) / 100 - current["paper_percent"], 6
        ),
        "pooled_training_inputs": 5000,
        "paper_match_certified": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    d = parser.parse_args().directory
    rows = [
        compare(d / f"ca2fl_{key}_final.json", d / f"bn_{key}.json")
        for key in ("010", "001")
    ]
    print(json.dumps(rows, indent=2))
    out = HERE / "ca2fl_paired.json"
    if out.exists():
        if rows != json.loads(out.read_bytes()):
            raise ValueError("Results differ from the published diagnostic")
    else:
        with out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(rows, f, indent=2, allow_nan=False)
            f.write("\n")

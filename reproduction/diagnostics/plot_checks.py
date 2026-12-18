"""Read published vector paths for consistency checks. Never treat them as trained scores.

Requires PyMuPDF 1.26.7. Download the two linked papers to .working/ca.pdf and
.working/lo.pdf before running. Grid coordinates and colors are page-specific.
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pymupdf

PINS = {
    "ca": "90912917e50d6a7ac5ec7edcee70cf7b7140be82198919309a067df76c26dc33",
    "lo": "90e032948cadd3be462a4bde45e8b549c9409495dca867c465f458a1555853ba",
}


def drawings(name, page):
    pdf = Path(".working") / f"{name}.pdf"
    if sha256(pdf.read_bytes()).hexdigest() != PINS[name]:
        raise ValueError("PDF differs from the reviewed version")
    with pymupdf.open(pdf) as document:
        return document[page - 1].get_drawings()


def series(paths, x, y, levels, color, n):
    # Horizontal grid lines in bottom-to-top drawing order. Ignore outer frame.
    grid = [
        d["rect"].y0
        for d in paths
        if abs(d["rect"].x0 - x) < 0.02
        and d["rect"].height == 0
        and d["rect"].width > 60
        and d["rect"].y0 <= y + 0.02
    ][:levels]
    assert len(grid) == levels and np.ptp(np.diff(grid)) < 0.001
    hits = [
        d
        for d in paths
        if x < d["rect"].x0 < x + 11
        and d["color"]
        and tuple(round(c * 255) for c in d["color"]) == color
        and d["rect"].width > 60
        and d["rect"].height > 30
    ]
    assert len(hits) == 1
    lines = hits[0]["items"]
    assert all(t[0] == "l" for t in lines)
    arr = np.array([lines[0][1]] + [item[2] for item in lines])
    assert (np.diff(arr[:, 0]) >= 0).all()
    tick = (grid[0] - grid[-1]) / (levels - 1)
    accuracy = (grid[0] - arr[:, 1]) / tick
    if n == 5:
        assert len(arr) == 5
        return round(float(70 + accuracy[-1] * 5), 2)
    # Lines in these charts have 500 equally spaced round positions.
    # Some collinear vertices were omitted in the published PDF.
    pos = (arr[:, 0] - arr[0, 0]) * (n - 1) / (arr[-1, 0] - arr[0, 0])
    assert np.max(np.abs(pos - pos.round())) < 0.005
    values = np.interp(np.arange(n - 5, n), pos.round(), 10 + 10 * accuracy)
    return {
        "last_five_percent": values.round(2).tolist(),
        "interpolated_count": int(
            5 - len(set(pos.round().astype(int)) & set(range(n - 5, n)))
        ),
        "mean_percent": round(float(values.mean()), 2),
    }


def extract():
    fig2 = drawings("ca", 9)
    fig3 = drawings("ca", 15)
    blue = (12, 132, 198)
    navy = (0, 44, 83)
    data = {}
    for alpha, rgb, x, count in [("0.1", blue, 192.313, 7), ("0.3", navy, 321.526, 8)]:
        a = series(fig2, 220.422, 394.285, 9, rgb, 500)
        b = series(fig3, x, 170.565, count, blue, 500)
        data[alpha] = {"figure_2b": a, "figure_3": b}
    sat = series(drawings("lo", 9), 336.764, 196.415, 7, (226, 173, 0), 5)
    return {
        "scope": "Approximate figure readings, no independent training.",
        "ca2fl_cifar10_resnet18": data,
        "lorm_eurosat_figure3_last_point": sat,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    result = extract()
    print(json.dumps(result, indent=2))
    target = Path(__file__).with_suffix(".json")
    if target.exists():
        assert json.loads(target.read_bytes()) == result
    else:
        with target.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, indent=2)
            f.write("\n")

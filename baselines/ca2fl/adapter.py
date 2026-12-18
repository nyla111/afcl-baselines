"""CPU-only CA²FL pooled-feature diagnostic using the original paper script."""

import json
from argparse import Namespace
from pathlib import Path

from reproduction.ca2fl import ca2fl


def run(parameters, seed, output):
    if set(parameters) != {"alpha", "rounds", "data", "download"}:
        raise ValueError("Expected alpha, rounds, data and download")
    if (
        type(parameters["rounds"]) is not int
        or parameters["rounds"] < 5
        or parameters["alpha"] not in (0.1, 0.01)
        or not __debug__
    ):
        raise ValueError(
            "Use at least five rounds, alpha 0.1 or 0.01 and enabled assertions"
        )
    if type(parameters["download"]) is not bool or not isinstance(
        parameters["data"], str
    ):
        raise ValueError("Expected a data path and boolean download")
    path = output / "trace.json"
    ca2fl.run(
        Namespace(
            seed=seed,
            output=path,
            device="cpu",
            model="pooled",
            checkpoint=None,
            stop_after=None,
            resume=None,
            data=Path(parameters["data"]),
            download=parameters["download"],
            alpha=parameters["alpha"],
            rounds=parameters["rounds"],
        )
    )
    return json.loads(path.read_bytes())["summary"]

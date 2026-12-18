"""Run the original MNIST rate sweep, with a configurable cap per rate."""

import json
from argparse import Namespace
from pathlib import Path

from reproduction.mnist import fedavg_mnist


def run(parameters, seed, output):
    if set(parameters) != {"rounds", "threads", "clients"} or any(
        type(v) is not int or v < 1 for v in parameters.values()
    ):
        raise ValueError("Expected positive integer rounds, threads and clients")
    if parameters["clients"] not in (1, 10, 20, 50, 100):
        raise ValueError("Unsupported number of MNIST clients")
    fedavg_mnist.run(
        Namespace(seed=seed, output=output, cache=Path(".working/mnist"), **parameters)
    )
    rates = [
        json.loads((output / f"rate_{j}.json").read_bytes())
        for j in fedavg_mnist.INDICES
    ]
    return {
        "dataset": "MNIST",
        "rate_count": len(rates),
        "round_cap": parameters["rounds"],
        "rates_reaching_97": sum(row["first_crossing"] is not None for row in rates),
    }

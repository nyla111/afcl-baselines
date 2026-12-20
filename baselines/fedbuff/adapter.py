"""Run the FLSim-faithful FedBuff simulator (Nguyen et al., AISTATS 2022) from the shared CLI.

The training loop is the one used for the earlier CIFAR-10 reproduction
(https://github.com/vumaikhanh/FedBuff-Reproduce, results_v2), copied unchanged
in fedbuff.py. This adapter only maps a JSON config onto its command-line options.
"""

import json

from baselines.fedbuff import fedbuff

# Options of fedbuff.py that a config may set. seed and the output folder come from the CLI.
ALLOWED = {
    "algo", "dataset", "data_root", "n_clients", "alpha", "split_seed", "concurrency", "K",
    "eta_l", "eta_g", "beta", "mu", "agg", "batch_size", "lr_norm", "dropout", "stale_exp",
    "duration_sd", "max_trips", "target", "stop_at_target", "kill_at", "kill_acc",
    "eval_every", "threads", "device",
}


def run(parameters, seed, output):
    unknown = set(parameters) - ALLOWED
    if unknown:
        raise ValueError(f"Unknown FedBuff options: {sorted(unknown)}")
    if "algo" not in parameters:
        raise ValueError("Set algo: fedbuff, fedasync, fedavg, fedavgm or fedprox")
    argv = []
    for key, value in parameters.items():
        argv += [f"--{key}", str(value)]
    args = fedbuff.get_parser().parse_args(argv + ["--seed", str(seed), "--out", str(output)])
    # Same normalisation as fedbuff.py's own entry point.
    if args.algo in ("fedavg", "fedprox"):
        args.beta = 0.0
    if args.algo != "fedprox":
        args.mu = 0.0
    res = fedbuff.run(args)
    return {
        "algo": args.algo,
        "dataset": args.dataset,
        "K": args.K if args.algo == "fedbuff" else None,
        "lr_norm": bool(args.lr_norm),
        "target_accuracy": args.target,
        "client_trips_to_target": res["trips_to_target"],
        "client_trips_run": res["history"][-1][0],
        "best_accuracy": round(res["best_acc"], 4),
        "final_accuracy": round(res["final_acc"], 4),
        "mean_staleness_server_steps": round(res["staleness_mean"], 2),
        "mean_concurrency_clients": round(res["concurrency_mean"], 1),
        "runtime_seconds": round(res["runtime_s"], 1),
        "units": "accuracy is a fraction of the test set; trips count completed client updates",
    }

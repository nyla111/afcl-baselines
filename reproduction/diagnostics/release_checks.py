"""Pinned LoRM command audit and FADAS scheduling replay. No model training.

Reads Git blobs from local clones in .working. Only the FADAS scheduling
statements and class assignment function are executed, after blob checks.
"""

import ast
import copy
import hashlib
import json
import random
import shlex
import subprocess
import textwrap
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

SOURCES = {
    "lorm": (
        "6d57b5d361f743f3ff0cd1371409bd7a1158de64",
        {
            "README.md": "6ab5923667593ae888f20aada1e21515d566c72e",
            "_datasets/seq_cifar100.py": "36c7d288c58fca00b22809984445daf6cbda4ac5",
            "_models/lorm.py": "0d590c27c07c7be6b2d0433a0b514b2998b4fa3c",
            "_networks/vit.py": "57b734184dd6ecbc0ac726d5cd80bb5afde66843",
            "utils/global_consts.py": "7c71c2aaa874fd6f3c742c873811945c2f8f066e",
        },
    ),
    "fadas": (
        "8c4df2367b1b4ef485d0334e19335260a8547417",
        {
            "asyncfl_forward.py": "c0b6babe28be81d63f72cb970354e2bbd54c8b0e",
            "g_delay_adaptive.py": "ad70ae097458d6842e42e385e9ad9f4f0161112b",
            "utils.py": "7762dbd95331d02d128562acb788f0208270c582",
            "options.py": "08fc2485a4cf3901735a73c21f10832a0d838079",
        },
    ),
}


def source(repo, path):
    rev, pins = SOURCES[repo]
    raw = subprocess.check_output(
        ["git", "-C", str(Path(".working") / repo), "show", f"{rev}:{path}"]
    )
    if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != pins[path]:
        raise ValueError(path)
    return raw.decode()


def lorm():
    lines = source("lorm", "README.md").splitlines()
    settings = source("lorm", "utils/global_consts.py")
    assert '"random_seed": (int, 42)' in settings
    assert '"participation_rate": (float, 1.0)' in settings
    assert "vit_base_patch16_224.augreg_in21k" in source("lorm", "_networks/vit.py")
    dataset = source("lorm", "_datasets/seq_cifar100.py")
    assert "K.RandomResizedCrop(size=(224, 224)" in dataset
    assert "transforms.Resize(size=(224, 224)" in dataset
    assert "K.Resize(size=(256, 256)" in dataset
    assert "N_TASKS = 10" in dataset
    assert (
        "torch.cuda.get_device_properties(0)"
        in source("lorm", "_models/lorm.py").splitlines()[252]
    )
    rows = []
    for number, beta, lr, rank in [
        (76, 0.5, 0.0003, 1),
        (79, 0.1, 0.0001, 16),
        (82, 0.05, 0.0005, 16),
    ]:
        flags = dict(
            s[2:].split("=", 1)
            for s in shlex.split(lines[number - 1])
            if s.startswith("--")
        )
        assert flags["dataset"] == "seq-cifar100" and flags["network"] == "vit"
        assert [
            int(flags[k])
            for k in ("num_clients", "num_comm_rounds", "num_epochs", "batch_size", "r")
        ] == [10, 5, 5, 16, rank]
        assert float(flags["distribution_alpha"]) == beta
        assert flags["lr_A"] == flags["lr_B"] == "-1"
        assert flags["train_matrix"] == "alt"
        assert float(flags["alpha_regmean_backbone"]) == 0
        assert float(flags["alpha_regmean_head"]) == 0.5
        actual = float(flags["lr"])
        rows.append(
            {
                "beta": beta,
                "rank": rank,
                "paper_lr": lr,
                "readme_lr": actual,
                "ratio": round(actual / lr, 5),
            }
        )
    return rows


def block(code, begin, end):
    return compile(
        textwrap.dedent("\n".join(code.splitlines()[begin - 1 : end])),
        f"lines_{begin}_{end}",
        "exec",
    )


def run_verified(statements, env):
    # Only the reviewed line ranges and function in the pinned Git blobs above.
    exec(statements, env)  # noqa: S102


def replay(name, large=True):
    # Deterministic scalar global model equals the zero-based version number.
    # A zero-change local trainer must return exactly that client's pull version.
    size, concurrent, buffer = (50, 25, 5) if large else (100, 20, 10)
    args = NS(
        seed=42,
        scale=1,
        num_users=size,
        frac=concurrent / size,
        update_freq=buffer,
        delay_type="large_delay" if large else "new_delay",
    )
    assert "--seed', type=int, default=42" in source("fadas", "options.py")
    starts = []

    class Frozen:
        def __init__(self, **kwargs):
            self.client = kwargs["idxs"]

        def update_weights_local(self, model, global_round, lrs):
            starts.append((global_round, self.client, model))
            return model, [model], 0, 0, 0

    # The released assignment function seeds torch as well. No torch draws
    # feed the event loop. Keep Python and NumPy seeding unmodified.
    fake = NS(
        manual_seed=lambda _: None,
        cuda=NS(manual_seed_all=lambda _: None),
        backends=NS(cudnn=NS()),
    )
    env = {
        "args": args,
        "np": np,
        "random": random,
        "torch": fake,
        "copy": copy,
        "user_groups": range(size),
        "LocalUpdate": Frozen,
        "train_dataset": None,
        "logger": None,
        "lrs": [],
        "print": lambda *a: None,
        "max_grad": [],
        "time_stamp": [0] * size,
        "completed_tasks_and_time": [],
        "taumax": [],
        "tauavg": [],
    }
    fn = next(
        n
        for n in ast.parse(source("fadas", "utils.py")).body
        if getattr(n, "name", None) == "generate_class_assignments"
    )
    run_verified(compile(ast.Module([fn], type_ignores=[]), "utils.py", "exec"), env)
    code = source("fadas", name)
    adaptive = name.startswith("g_")
    run_verified(block(code, 68 if adaptive else 67, 78 if adaptive else 77), env)
    run_verified(block(code, 115, 122), env)
    send = block(code, 152, 199 if adaptive else 202)
    replace = block(code, 221 if adaptive else 217, 231 if adaptive else 228)
    first = None
    wrong = 0
    first_accepted = None
    trace = []
    version_maxima = []
    understated = 0
    for r in range(500):
        env.update(
            epoch=r,
            global_model=r,
            last_round_global_model=r - 1,
            par_before=[r],
            update_weights=[],
            update_delta=[],
            update_loss=[],
            update_acc=[],
            delay=[],
        )
        active = env["completed_tasks_and_time"]
        offset = len(active)
        before = len(starts)
        # Match new starts by client ID after the release sorts the queue.
        run_verified(send, env)
        assert len(active) == concurrent and len({x[3] for x in active}) == concurrent
        new = starts[before:]
        assert len(new) == concurrent - offset
        submitted = {item[3]: item[0][0] for item in active}
        for t, c, pull in new:
            if submitted[c] != 0:
                wrong += 1
                assert submitted[c] == pull - t == -1
                if first is None:
                    first = {
                        "dispatch": t,
                        "client": int(c),
                        "pull": pull,
                        "timestamp": env["time_stamp"][c],
                        "expected_delta": 0,
                        "observed_delta": submitted[c],
                    }
        a = active[:buffer]
        # The frozen trainer returns the pull version itself as the client model.
        version_maxima.append(max(r - record[2] for record in a))
        for record, delay in zip(a, env["delay"], strict=True):
            lag = r - record[2]
            assert lag - delay == -record[0][0]
            understated += int(lag > delay)
            if record[0][0] != 0 and first_accepted is None:
                first_accepted = {
                    "round": r,
                    "client": int(record[3]),
                    "reported_lag": delay,
                    "model_lag": lag,
                }
        trace.append([r, [int(x[3]) for x in a], env["delay"]])
        run_verified(replace, env)
    assert wrong == 499 * (buffer - 1)
    tau = env["taumax"]
    assert len(tau) == 500
    return {
        "case": "large" if large else "mild",
        "users": size,
        "concurrency": concurrent,
        "buffer": buffer,
        "class_sizes": np.bincount(env["class_assignments"], minlength=3).tolist(),
        "starts": len(starts),
        "nonzero_null_updates": wrong,
        "first": first,
        "first_accepted": first_accepted,
        "delay": {
            "mean": float(np.mean(tau)),
            "median": float(np.median(tau)),
            "max": max(tau),
        },
        "accepted": buffer * len(trace),
        "accepted_lag_understated": understated,
        "pull_version_delay": {
            "mean": float(np.mean(version_maxima)),
            "median": float(np.median(version_maxima)),
            "max": max(version_maxima),
        },
        "trace_sha256": hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
    }


def inspect():
    rows = []
    for case in (True, False):
        a = replay("asyncfl_forward.py", case)
        b = replay("g_delay_adaptive.py", case)
        assert a == b
        rows.append(a)
    return {
        "revisions": {k: v[0] for k, v in SOURCES.items()},
        "lorm": lorm(),
        "fadas": rows,
        "scope": "Pinned command and 500-round queue checks with no client training. No accuracy.",
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for verification")
    result = inspect()
    print(json.dumps(result, indent=2))
    path = Path(__file__).with_name("release_checks.json")
    if path.exists():
        assert result == json.loads(path.read_bytes())
    else:
        with path.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(result, out, indent=2)
            out.write("\n")

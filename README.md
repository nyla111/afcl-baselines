# afcl-baselines

Baselines for asynchronous federated continual learning (AFCL), including work toward a reproduction of C²-AFCL.

**[Paper reproduction progress](reproduction/PROGRESS.md)** · [Release discrepancies](reproduction/RELEASES.md) · [Synthetic checks](reproduction/README.md)

This repository provides a method registry and CPU test suite. Each entry records the task protocol, paper and execution path. The smoke suite checks synthetic events, metrics and configuration. Separate paper experiments use their own data and evaluation rules. The standardized benchmark remains open.

## Usage

Use Linux with Python 3.12. The first setup downloads dependencies and the [pinned NCCL benchmark](https://github.com/YichenLi-Hust/NCCL/tree/6788abc122f801d9eb4939e0de0717e95ab43040). No GPU, API token or tracking account is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m afcl list
python -m afcl catalog c2afcl
python -m afcl prepare
python -m afcl run c2afcl --seed 0
python -m afcl check results/c2afcl/0
python -m unittest discover -s tests -v
```

Use a fresh output folder for each run. To run the complete test matrix with a single command after installing the dependencies, use `python -m afcl.suite --jobs 2 --output results/suite`. This downloads the pinned input if needed. For offline reuse, supply the pinned archive with `python -m afcl prepare --archive /path/to/NCCL_Benchmark.zip` before the first run.

## Inventory

| Protocol | Available smoke commands | What differs |
|---|---|---|
| Asynchronous task arrival | `c2afcl`, `c2afcl-stress` | Per-task buffering and replay. Stress mode uses K=3 and rejects uploads with positive staleness. |
| Asynchronous concept drift | `rc-fcl` | Separate drift and forgetting semantics. |
| Synchronized stream | `fedavg`, `fedavg-replay`, `fot`, `fedssi`, `re-fed`, `fedcbdr`, `fedweit`, `glfc`, `target`, `pfeddil`, `special` | Survey runner. The first command explicitly sets memory to zero. The second keeps NCCL’s exemplar replay. |
| Fixed data | `fedavg-static` | Fixed-data sanity check. |
| Catalog only | FedBuff, FedAsync, FedSpace, Fed-CPrompt, CA²FL, FADAS, LoRM, Fed3R, FedNCM | Links and comparison roles only. These entries have no executable adapter here. |

See [the registry](baselines/registry.json) for paper links. The 15 executable configurations cover 13 distinct NCCL IDs. Plain FedAvg and the stress diagnostic are explicit variants. Different protocols and label spaces remain separate. Do not rank the synthetic results.

## How to interpret a run

- [Source adapter](baselines/nccl.py) verifies the SHA-256 of the archive, normalizes the Python package directory name and executes the original Python files in a temporary directory. The archive and weights are excluded from Git. The adapter handles external software, so review the source before executing it.
- [Event checks](core/scheduler/__init__.py) validate client availability, pull version, admission, task buffer membership, counts, and final partial drains against the native C²-AFCL files. Terminal steps are inferred from pending counts and the last evaluation version. This check cannot certify tensor values or model quality.
- [Run checks](core/evaluation/__init__.py) preserve the original accuracy units. The independent [paired evaluator](core/evaluation/accuracy.py) accepts a single array of logits and reports true-task, released-class and global-head scores on the same rows. It is available for future adapters. The upstream smoke commands use their own evaluators.
- [Smoke evidence](reproduction/smoke.json) records seed, protocol, evaluation count, metric-file hash and C²-AFCL event checks. [Review notes](reproduction/README.md) describe the test environment and limits.

## Configuration boundaries

[Paper records](configs/paper/) are source-specific audit targets. [Benchmark settings](configs/benchmark/async-fcl.json) are an unfilled draft. Neither is an input to the synthetic test runner. A future paper comparison needs the native code revision, exact preprocessing, label space, evaluation window, seeds and stop rule. Keep any benchmark overrides separate. Before adding a common comparison, fix the availability trace, legal task signals, memory, client work, tuning budget, evaluation endpoint and partial-buffer policy.

## Attribution

The launch path uses [YichenLi-Hust/NCCL](https://github.com/YichenLi-Hust/NCCL) at commit `6788abc122f801d9eb4939e0de0717e95ab43040`. This is a benchmark implementation. Native support in NCCL alone does not establish that a method used these exact files in its published experiments. Cite the underlying method and benchmark for research use. Original third-party implementations, data and weights remain at their sources.

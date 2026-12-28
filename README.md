# afcl-baselines

Baselines for asynchronous federated continual learning (AFCL), including work toward a reproduction of C²-AFCL.

**[Contributor guide](CONTRIBUTING.md)** · [Paper reproduction progress](reproduction/PROGRESS.md) · [Release discrepancies](reproduction/RELEASES.md) · [Synthetic checks](reproduction/README.md)

Start on `review/benchmark-foundation`. Each method keeps its own training loop, data and evaluation rules. The shared command selects an implementation and records each run in a fresh directory. The standardized benchmark remains open.

## Usage

Use Python 3.12 on Linux or WSL. Run these commands from the repository root. The first smoke check downloads the [pinned NCCL benchmark](https://github.com/YichenLi-Hust/NCCL/tree/6788abc122f801d9eb4939e0de0717e95ab43040). No GPU, API token or tracking account is required.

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

`python -m afcl list` shows the available modes. **smoke** runs NCCL on synthetic CPU data without a config. **config** runs a registered method adapter with an explicit JSON file. **catalog** records a reference pending integration. Both modes are available for `fedavg-static`. A method may also have separate paper scripts outside the CLI.

### Run a method with its own config

The short MNIST example downloads verified inputs on first use and caps each of 11 learning rates at one round. It exercises the original FedAvg training code. No NCCL download is needed for config runs.

```bash
python -m afcl run fedavg-static --config configs/examples/fedavg-static.json --seed 0
python -m afcl check results/config/fedavg-static/0
```

The [CA²FL example](configs/examples/ca2fl.json) runs five rounds using pooled features and a torchvision CIFAR-100 cache under `.working/cifar100`. Set `download` to true in a local copy if needed. It has no test accuracy endpoint.

```bash
python -m afcl run ca2fl --config configs/examples/ca2fl.json --seed 0
```

The [FedBuff example](configs/examples/fedbuff.json) checks the asynchronous simulator on synthetic images in about a minute. The same adapter runs FedAsync, FedAvg, FedAvgM and FedProx through `algo`. See the [CIFAR-10 results and open discrepancies](baselines/fedbuff/README.md). [History checks](reproduction/public_histories.py) recompute the logged crossings.

```bash
python -m afcl run fedbuff --config configs/examples/fedbuff.json --seed 0
```

Use `--output results/my-new-run` for a fresh destination. Config runs store the input snapshot, seed, status, stdout, method artifacts and summary. The check verifies the recorded adapter, completion and config and summary hashes. Paper verification uses the linked experiment reports.

### Synthetic CPU checks

| Protocol | Available smoke commands | What differs |
|---|---|---|
| Asynchronous task arrival | `c2afcl`, `c2afcl-stress` | Per-task buffering and replay. Stress mode uses K=3 and rejects uploads with positive staleness. |
| Asynchronous concept drift | `rc-fcl` | Separate drift and forgetting semantics. |
| Synchronized stream | `fedavg`, `fedavg-replay`, `fot`, `fedssi`, `re-fed`, `fedcbdr`, `fedweit`, `glfc`, `target`, `pfeddil`, `special` | Survey runner. The first command explicitly sets memory to zero. The second keeps NCCL’s exemplar replay. |
| Fixed data | `fedavg-static` | Fixed-data sanity check. |
| Catalog only in the CLI | FedAsync, FedSpace, Fed-CPrompt, FADAS, LoRM, Fed3R, FedNCM | Training integration is pending. FedAsync is available as a comparator through the FedBuff config. |

See [the registry](baselines/registry.json) for paper links. The 15 smoke configurations cover 13 distinct NCCL IDs. Plain FedAvg and the stress diagnostic are explicit variants. Different protocols and label spaces remain separate. Do not rank the synthetic results.

### Find previous work

| Location | Contents |
|---|---|
| [Progress](reproduction/PROGRESS.md) | Paper targets, observations, open questions and links to reports |
| [MNIST](reproduction/mnist/) · [CA²FL](reproduction/ca2fl/) · [SPECIAL](reproduction/special/) | Training scripts, saved evidence, verifiers and relevant notebook builders |
| [Diagnostics](reproduction/diagnostics/) | Release checks, controlled experiments, GLFC GPU record and notebook builder |
| [Before reorganization](https://github.com/nyla111/afcl-baselines/tree/901cf259a9602f8b434a2a4234427799bc29a272/reproduction) | Original paths for historical citations and commands |

## How to interpret a run

- [Source adapter](baselines/nccl.py) verifies the SHA-256 of the archive, normalizes the Python package directory name and executes the original Python files in a temporary directory. The archive and weights are excluded from Git. The adapter handles external software, so review the source before executing it.
- [Event checks](core/scheduler/__init__.py) validate client availability, pull version, admission, task buffer membership, counts, and final partial drains against the native C²-AFCL files. Terminal steps are inferred from pending counts and the last evaluation version. This check cannot certify tensor values or model quality.
- [Run checks](core/evaluation/__init__.py) preserve the original accuracy units. The independent [paired evaluator](core/evaluation/accuracy.py) accepts a single array of logits and reports true-task, released-class and global-head scores on the same rows. It is available for future adapters. The upstream smoke commands use their own evaluators.
- [Smoke evidence](reproduction/smoke.json) records seed, protocol, evaluation count, metric-file hash and C²-AFCL event checks. [Review notes](reproduction/README.md) describe the test environment and limits.

## Configuration boundaries

[Paper records](configs/paper/) are source-specific audit targets. [Benchmark settings](configs/benchmark/async-fcl.json) are an unfilled draft. Neither is an input to the synthetic test runner. A future paper comparison needs the native code revision, exact preprocessing, label space, evaluation window, seeds and stop rule. Keep any benchmark overrides separate. Before adding a common comparison, fix the availability trace, legal task signals, memory, client work, tuning budget, evaluation endpoint and partial-buffer policy.

## Attribution

The launch path uses [YichenLi-Hust/NCCL](https://github.com/YichenLi-Hust/NCCL) at commit `6788abc122f801d9eb4939e0de0717e95ab43040`. This is a benchmark implementation. Native support in NCCL alone does not establish that a method used these exact files in its published experiments. Cite the underlying method and benchmark for research use. Original third-party implementations, data and weights remain at their sources.

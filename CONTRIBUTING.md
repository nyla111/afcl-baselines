# Adding a baseline

Start with one small, reproducible run. Each contributor owns the method's training loop and paper settings. The CLI handles method selection, seed, output location and run records. Shared benchmark settings are still undecided.

## 1. Start a branch

```bash
git clone --branch review/benchmark-foundation https://github.com/nyla111/afcl-baselines.git
cd afcl-baselines
git switch -c integrate/fedbuff
```

Replace `fedbuff` with your method. If you already have a checkout, start your branch from the latest `origin/review/benchmark-foundation`. Use a fork if needed. Follow the [README setup](README.md#usage) and try one smoke check before changing code.

## 2. Preserve the original experiment

- Record the paper, source URL and revision, environment, command, dataset, split, seed, metric and stopping rule in `baselines/<module>/README.md`. Keep existing results and describe any differences from the paper. Link the source if redistribution is unclear.
- Keep the original config alongside the method or under `configs/paper/`. Leave existing target records intact. Give the small CPU example its own file under `configs/examples/`.
- Keep original implementations distinguishable from NCCL and from later modifications. For C²-AFCL, retain the existing `nccl_id` for synthetic checks. Add a separate config adapter for the reproduction.
- For FedBuff and FedAsync, `python reproduction/public_histories.py` verifies earlier CIFAR-10 logs. It does not launch training. Coordinate shared utilities before copying code. Keep each method's aggregation and timing rules explicit.

## 3. Connect the method

Use [the FedAvg adapter](baselines/fedavg_static/adapter.py) and [its config](configs/examples/fedavg-static.json) as a working example. The [CA²FL adapter](baselines/ca2fl/adapter.py) shows how to retain a native trace file.

1. Add `baselines/<module>/adapter.py`. Use a valid Python module name such as `fedbuff`. Define `run(parameters, seed, output)`. The arguments are a dictionary, an integer and an existing empty `Path` for method artifacts. Validate method-specific settings, pass the seed to the original implementation and return a nonempty JSON-compatible summary with explicit metric units. Raise an exception on failure. Keep optional dependencies local to the method.
2. In [the registry](baselines/registry.json), add `"adapter": "fedbuff.adapter"` to the existing entry. For a new method, add a unique `id`, `label`, `role`, `protocol`, paper link and adapter. The runner imports the adapter from the `baselines` package. No central training-loop edits are needed.
3. Add `configs/examples/<id>.json` with exactly two fields. Set `method` to the registry ID and `parameters` to a JSON object of options your adapter accepts. Pass seed and output through the CLI. Keep secrets out of the config because it is copied to the run directory.
4. Add a test for a small run or a method invariant. Keep extra packages, download sizes and GPU requirements documented.

## 4. Check and submit

After registering the method, replace `fedbuff` below with its ID. Choose a fresh output directory on every retry.

```bash
python -m afcl list
python -m afcl run fedbuff --config configs/examples/fedbuff.json --seed 0 --output results/fedbuff-first
python -m afcl check results/fedbuff-first
python -m unittest discover -s tests
```

The output contains `launch.json`, `config.json`, `summary.json`, `stdout.log` and `artifacts/`. The check validates the launch record and saved config and summary. Method-specific tests establish what the metrics mean. Label synthetic checks, reduced runs and full paper runs separately.

Open a draft PR targeting **`review/benchmark-foundation`**. Include the exact command, expected output, observed result and unresolved issues. Keep data, weights, checkpoints, private notebooks and raw logs out of Git. Share only reviewed summaries or small verification records. A first PR can stop after a successful small run or a documented upstream blocker.

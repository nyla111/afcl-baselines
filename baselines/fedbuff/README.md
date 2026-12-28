# FedBuff (and its comparators FedAsync, FedAvg, FedAvgM, FedProx)

**Paper:** J. Nguyen et al., *Federated Learning with Buffered Asynchronous Aggregation*, AISTATS 2022, PMLR 151. [PDF](https://proceedings.mlr.press/v151/nguyen22b/nguyen22b.pdf)

**Original reproduction:** [vumaikhanh/FedBuff-Reproduce](https://github.com/vumaikhanh/FedBuff-Reproduce), commit `24028555eb12dc03b225664dc7eb1c50231ecb20`. The logs are in `results_v2/` there.

**Owner:** Vũ Mai Khanh

## What is in this folder

| file | role |
|---|---|
| `fedbuff.py` | The simulator used for the reproduction. The training code is unchanged. The result now also records whether the run diverged. |
| `adapter.py` | Maps a JSON config onto `fedbuff.py`'s options for `python -m afcl run`. `eta_l`, `eta_g` and `lr_norm` are required, plus `beta` for FedAvgM and `mu` for FedProx. A diverged run fails. |
| `check_semantics.py` | The 16 original checks. Only the import line was changed, to `from baselines.fedbuff import fedbuff`. |
| `run_all.py` | The original sweep runner, with added `--algos` and `--lr_norm` options. |
| `summarize.py`, `prepare_data.py` | The table builder and the CIFAR-10 download script, copied unchanged. |

## Not the authors' code

The paper names no simulator and releases no code. `fedbuff.py` re-implements each component following the source code of Meta's [FLSim](https://github.com/facebookresearch/FLSim): SimpleConvNet (31,594 parameters), LR-Norm, the summed buffer, FedAsync mixing, the simulated clock, and FedAvg/FedAvgM/FedProx. FLSim is very likely what the authors used (same group, and it has a `FedBuffAggregator`), but this is an inference.

## Original experiment

- **Data:** CIFAR-10, 5,000 clients with 10 images each. The split is Dirichlet(0.1) with split seed 0. Accuracy is measured on the 10,000 CIFAR-10 test images (see the discrepancies section).
- **Training:** 1 local epoch, batch size 32, concurrency 1,000. Client durations are half-normal and clients arrive at a constant rate. Hyperparameters come from Table 4 of the paper.
- **Metric:** thousands of completed client trips until test accuracy first reaches 60%. Evaluation happens every 5,000 trips. A run stops at 60%, or at 600k trips. A run that stays under 20% at 100k trips is stopped as "no learning".
- **Seeds:** 0, 1, 2.
- **Environment:** PyTorch 2.7.1 with CUDA, one RTX 5060 Ti (vast.ai).
- **Commands** (from this folder):
  - `python prepare_data.py`
  - `python run_all.py --phase 1 2 --device cuda --jobs 2`
  - `python run_all.py --phase 3 --device cuda --jobs 2`
  - `python summarize.py --results results_v2 --save report`
- **Baselines without LR-Norm:** `python run_all.py --phase 1 --algos fedasync fedavgm fedavg fedprox --lr_norm 0 --device cuda --jobs 2`. This writes to `results_nolrn/`.

## Results (thousand client trips to 60%, mean ± std over 3 seeds)

| Method | Ours | Paper |
|---|---|---|
| FedBuff K=10 | 73.3 ± 5.8 | 67.5 ± 7.4 |
| FedBuff K=1 | 113.3 ± 2.9 (71.7 ± 2.9 with η_g × 3) | 76.7 ± 9.6 |
| FedBuff K=100 | 103.3 ± 15.3 | 102.5 ± 2.0 |
| FedAsync, without LR-Norm | 80.0 ± 10.0 | 73.3 |
| FedAsync, with LR-Norm | 126.7 ± 7.6 | 73.3 |
| FedAvgM, without LR-Norm | 133.3 ± 5.8 | 122.7 |
| FedAvgM, with LR-Norm | 331.7 ± 29.3 | 122.7 |
| FedAvg | > 600 (best acc. 0.558) | 386.7 |
| FedProx | > 600 (best acc. 0.558) | 292.7 |

The relative costs against FedBuff K=10 match the paper for FedAsync (1.09×) and FedAvgM (1.82×) when the baselines run **without** LR-Norm.

## Discrepancies and changes

1. **LR-Norm is applied to FedBuff only.** With LR-Norm on every method, FedAsync and FedAvgM are 2–3× slower than the paper. With it off for the baselines, they match. The paper does not say this; we infer it from these runs. The inference is limited: every client has 10 images and takes one step with B = 32, so LR-Norm only multiplies the client learning rate by 10/32. These runs cannot separate "LR-Norm on FedBuff only" from a learning rate that differs by a factor of 3.2.
2. **The buffer is summed, not averaged.** We follow FLSim's `WEIGHTED_SUM`. A first version that averaged the buffer made FedBuff slower than FedAvgM.
3. **FedAvg and FedProx are not reproduced.** No run reached 60% before the 600k-trip limit, so the gap is more than 1.55× for FedAvg and more than 2.05× for FedProx. The cause is unexplained.
4. **FedBuff K=1** is 48% slower than the paper at the paper's η_g, and matches at η_g × 3.
5. **Evaluation split.** We report accuracy on the 10,000 test images. The paper says "validation" accuracy, so its split is unresolved (see `reproduction/RELEASES.md`).
6. **Hyperparameter search.** The paper tunes with Bayesian optimisation; we only sweep η_g along one dimension.

## Small run through the shared CLI (CPU, synthetic data, about 1 minute)

```bash
python -m afcl run fedbuff --config configs/examples/fedbuff.json --seed 0 --output results/fedbuff-first
python -m afcl check results/fedbuff-first
python -m unittest discover -s tests -p test_fedbuff.py
```

The example config uses `dataset: "fake"`: synthetic 32×32 images, 500 clients, concurrency 100 and 3,000 trips. It checks the pipeline only and says nothing about the paper's numbers. The full CIFAR-10 runs are the ones listed under "Original experiment" above.

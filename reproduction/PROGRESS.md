# Paper reproduction progress

**18 December 2026** · [Source discrepancies and decisions](RELEASES.md) · [Synthetic suite](README.md) · [Full method registry](../baselines/registry.json)

No full accuracy reproduction has been certified. This page tracks each paper under its own protocol. Comparisons across rows would mix different tasks, inference rules and metrics. The common [benchmark design](../configs/benchmark/async-fcl.json) remains separate.

## Latest checks

[GLFC and four further protocols](PROTOCOLS.md) · [Offline measurements](diagnostics/protocol_checks.json) · [SPECIAL training code](special/special_pacs.py)

**GLFC paused after three native failures on a Kaggle T4.** All three paper seeds stopped in the official CIFAR-100 loader before the first round completed. One client completed 20 epochs with a training-only compatibility change. No global accuracy was measured.

**[SPECIAL on PACS](PROTOCOLS.md#pacs-training-results) completed all three seeds.** Mean accuracy was 25.31% versus 45.29% in the paper, a shortfall of 19.98 percentage points. Backward transfer averaged −10.45 points versus −11.66. Our reconstruction already trailed by about 21.11 points when the first three domains were initially learned. All [saved counts and client schedules](special/special_pacs.json) and 12 split hashes were verified. The cause remains unresolved.

[Full CA²FL results](ASYNC_AUDIT.md#gpu-continuation) · [Test counts](ca2fl/ca2fl_full.json) · [Eight additional baseline checks](REMAINING.md) · [Recomputed values](diagnostics/remaining_checks.json)

**CA²FL completed both 500-round runs.** At α = 0.1 the mean was 34.166% versus 59.50% in the paper. At α = 0.01 the mean was 10.692% versus 37.30%. These seed-0 reconstructions missed the paper by 25.334 and 26.608 percentage points respectively. No verified author implementation was available to isolate the cause.

A separate [batch normalization check](ASYNC_AUDIT.md#batch-normalization-sensitivity) improved the paired replay by 4.804 and 10.248 percentage points with extra access to pooled training inputs. Both scores still fell short. Keep this diagnostic separate from the primary reproduction and the standardized benchmark.

| Method | What we measured | Accuracy status |
|---|---|---|
| [FADAS](ASYNC_AUDIT.md#fadas) | Reproduced all three large-delay statistics over 500 rounds. Mean 10.888, median 6, maximum 127. | Paused. Both official runners produced nonzero updates from unchanged clients in a controlled replay. |
| [LoRM](ASYNC_AUDIT.md#lorm) | Two of three CIFAR-100 command learning rates differ from Appendix D.2. The training transforms also differ. | Paused before training. No measured accuracy gap. |
| [CA²FL](ASYNC_AUDIT.md#ca2fl) | Verified 10,000 client updates by schedule and recomputed the means from rounds 496–500. | Both runs complete. Accuracy gap unresolved. |
| [RC-FCL](PROTOCOLS.md#rc-fcl) | Three [CIFAR-100 allocations](REMAINING.md#rc-fcl) verified. On controlled features the printed distance gives 0.414657 and the NCCL trainer gives 0.38. | Opposite drift decisions at 0.4. Resolve the score definition. |
| [FedCBDR](REMAINING.md#fedcbdr) | The official supplement and GitHub entry points import eight missing method modules. | Paused at import. |
| [TARGET](REMAINING.md#target) | Missing base import. The paired loaders truncate real batches on 79/80 controlled non-IID partitions. | Paused. No claim about historical sample loss. |
| [FedWeIT](REMAINING.md#fedweit) | The sender rule keeps 69.85% of dense weights under distinct masks. Paper describes 30%. | Paused. Actual trained mask distribution unknown. |
| [GLFC](PROTOCOLS.md#glfc) | Official SGD schedule differs at 500 of 2,000 epoch positions. A separate [ablation mean](REMAINING.md#glfc-special-and-pfeddil) differs by 4.63 points. | CIFAR-100 target 66.9% mean. [All three seeds blocked](diagnostics/glfc_gpu.json) on NumPy 2.1.3. |
| [SPECIAL](PROTOCOLS.md#special) | [PACS logs](special/special_log.json) match all three exports, 360 rounds and 1,440 client updates. Separate VLCS split question remains open. | Completed. PACS accuracy 25.31 ± 1.89% versus 45.29 ± 0.92%. No numerical match. |
| [pFedDIL](PROTOCOLS.md#pfeddil) | Across-client pooling reversed a controlled prediction. DomainNet default threshold 0.5 versus 0.8 in Table 3. | Preserve personalized evaluation before scoring. |
| [Re-Fed](PROTOCOLS.md#re-fed) | Rescoring identical gradients changed membership at 22 of 63 cache sizes. | [25.61 ± 0.88% target](REMAINING.md#re-fed). Survey adapter differs from Eqs. 4–5. |

## New training on real data

[McMahan et al., Table 1](https://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf) measures rounds to **97% MNIST test accuracy**. We reconstructed the static 2NN IID row with 100 clients, ten sampled without replacement each round, 600 images per client, one local epoch and batch size ten. It is a FedAvg control for the registry. It does not measure continual learning.

**Discrepancy.** Three seeds reached the accuracy threshold in 34.65 rounds on average, 52.35 fewer than the published 87. The sample standard deviation was 0.98 rounds. The accuracy threshold was reached in every seed. The paper's communication cost remains unreproduced.

| Seed | Interpolated rounds, best rate per round | Fastest single rate, interpolated rounds | First integer round reaching 97% |
|---|---:|---:|---:|
| 0 | 34.56 | 34.79 | 35 |
| 1 | 35.67 | 35.70 | 36 |
| 2 | 33.71 | 33.73 | 34 |
| Mean | 34.65 | 34.74 | 35 |

All three fastest single curves used learning rate 0.215443. A separate seed-0 replay used ordinary serial PyTorch SGD at this rate with the same draw hash. It crossed at 35.16 versus 34.79 batched. The first difference occurred at round 5, with 9,223 versus 9,225 correct. The largest absolute difference over 35 rounds was 34 of 10,000. This small difference in crossing times does not explain the paper gap. The [full-epoch unit test](../tests/test_fedavg_mnist.py) checks batched weights against autograd in double precision. Historical training details remain unresolved. We have no evidence assigning the discrepancy to the original authors.

[Extended Appendix A, Table 4](https://arxiv.org/pdf/1602.05629) gives 92 rounds for the same stated setting. Table 1 is the primary comparison. Differences use observed minus published, so negative means faster. The 199,210-parameter network has two 200-unit ReLU layers. Each client uses plain SGD and each server update averages ten equally sized client models.

We used a seeded IID partition, independent shuffling within clients, pixels scaled to [0,1], Glorot uniform initialization, zero biases, two CPU threads and evaluation after each round on all 10,000 test examples. The rate grid is 0.1 × 10^(j/6) for integer j from −5 to 5. The exact historical seeds, initialization and grid origin are unresolved. Each rate shares the same client and batch draws for a given seed. After a hit, later rates only need to reach the earliest observed crossing round. The initial cap is 120 rounds. All rates are retained, including misses.

The paper selects the best rate per round, takes the running maximum and interpolates the crossing. This test-based procedure is restricted to reproducing the paper's statistic. Do not use these rates for benchmark selection. The fixed-rate sensitivity takes the fastest single curve in each seed.

### Verify or rerun

[Per-round counts and draw hashes](mnist/mnist_iid.json) · [Exact training and replay revision](https://github.com/nyla111/afcl-baselines/tree/77186db2a0f55e6702740963e4e0bf6b486893ca/reproduction) · [Training](mnist/fedavg_mnist.py) · [Serial replay](mnist/replay_mnist.py) · [Independent metric calculation](mnist/report_mnist.py)

From the repository root with the [pinned environment](../requirements.txt), run `python reproduction/mnist/report_mnist.py` to check the published counts and recompute the metrics offline. To train from scratch, use a fresh directory. The first command downloads four checksum-verified MNIST files into the ignored cache.

```bash
for seed in 0 1 2; do
  python reproduction/mnist/fedavg_mnist.py --seed "$seed" --output "results/mnist_iid_$seed"
done
python reproduction/mnist/replay_mnist.py results/mnist_iid_0 --index 2
python reproduction/mnist/report_mnist.py --build results --output results/check.json
```

## External histories

[Nguyen et al., Tables 1 and 2](https://proceedings.mlr.press/v151/nguyen22b/nguyen22b.pdf) report thousands of completed client trips to 60% validation accuracy on CIFAR-10. Lower is better. [Twelve public histories](https://github.com/vumaikhanh/FedBuff-Reproduce/tree/24028555eb12dc03b225664dc7eb1c50231ecb20/results_v2) give the following first logged crossings. These are independent calculations from existing runs. No new training is claimed here.

| Method | Paper | Logged seeds 0, 1, 2 | Mean | Difference | Relative difference |
|---|---:|---|---:|---:|---:|
| FedBuff K=1 | 76.7 | 115, 115, 110 | 113.33 | +36.63 | +47.76% |
| FedBuff K=10 | 67.5 | 70, 70, 80 | 73.33 | +5.83 | +8.64% |
| FedBuff K=100 | 102.5 | 90, 120, 100 | 103.33 | +0.83 | +0.81% |
| FedAsync within this comparison | 73.3 | 125, 135, 120 | 126.67 | +53.37 | +72.81% |

Run `python reproduction/public_histories.py` to verify the pinned Git blobs and recompute the crossings. All use 5,000 clients, concurrency 1,000 and split seed 0. Evaluations occur every 5,000 trips. The [evaluation split is unresolved](RELEASES.md), including for K=100. FedAsync here is a comparator in the FedBuff study, logged with learning rate normalization on. With it off, the same study [reports 80.0](../baselines/fedbuff/README.md#results-thousand-client-trips-to-60-mean--std-over-3-seeds).

## Paper targets still open

A missing observation means there is no comparable endpoint. Follow the [revision links and decisions](RELEASES.md) before committing more training time.

| Method | Paper setting | Published target | Status and next step |
|---|---|---|---|
| [C²-AFCL](https://proceedings.mlr.press/v306/li26gx.html) | Table 1, CIFAR-100 | AC 42.57%, FS 27.36 pp | Event checks only. Resolve two-run metric windows and native split. |
| [FedSpace](https://arxiv.org/pdf/2304.03626) | Table 1, CIFAR-100, 50 clients | 37.18% top-1 | Paused. Release issues and incomplete pretraining. |
| [Fed-CPrompt](https://arxiv.org/pdf/2307.04869) | Table 3, asynchronous CIFAR-100, IID / label skew | Accuracy 75.70 / 62.60, forgetting 9.82 / 10.55 | Paused. Early stopping can skip a client task. |
| [FedSSI](https://proceedings.mlr.press/v267/li25cq.html) | Tables 2 and 9, CIFAR-100, ten tasks | Final 37.96%, average 45.28% | Boundary check only. Resolve old-data access. |
| [FOT](https://proceedings.iclr.cc/paper_files/paper/2024/file/cf53f12ab4ea81d942f16162f7f37e6c-Paper-Conference.pdf) | Table 1, CIFAR-100 IID / non-IID | ACC 71.90 / 66.31, FGT 0.87 / 0.60 | Paused. Rank edge case and partition labels. |
| [Fed3R and FedNCM](https://proceedings.mlr.press/v235/fani-24a.html) | Table 6, frozen features, CIFAR-100 | 63.20% / 51.00% | Paused. Confirm native transforms and head bias. |
| [LoRM](https://proceedings.iclr.cc/paper_files/paper/2025/file/d79b8c42f61b51722992705022134ef3-Paper-Conference.pdf) | Table 1, CIFAR-100, β 0.5 / 0.1 / 0.05 | Final average accuracy 86.95 / 81.75 / 82.76 | [Resolve release settings and seed list](ASYNC_AUDIT.md#lorm). |
| [CA²FL](https://proceedings.iclr.cc/paper_files/paper/2024/file/464c70add1e8119c4301de4e1dde17b4-Paper-Conference.pdf) | Table 2, CIFAR-100, Dirichlet 0.1 / 0.01 | Last five rounds 59.50% / 37.30% | [Measured 34.166% / 10.692%](ASYNC_AUDIT.md#gpu-continuation). No numerical match. |
| [FADAS](https://proceedings.mlr.press/v235/wang24bv.html) | Tables 2 and 4, CIFAR-10, Dirichlet 0.1 / 0.3 | Mild 77.68% / 82.93%, large 72.00% / 73.27% | [Resolve pull version and delta reference](ASYNC_AUDIT.md#fadas) before scoring. |

Other registry entries remain unscored. When updating this page, record the source revision, dataset and split, model, seeds, metric, endpoint, discrepancy and evidence link. Keep blocked runs visible. Reserve a numerical match for a verified comparable protocol.

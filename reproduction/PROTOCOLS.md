# GLFC and four further paper checks

18 December 2026 · [Progress](PROGRESS.md) · [Measurements](diagnostics/protocol_checks.json) · [Check code](diagnostics/protocol_checks.py)

Only GLFC uses the original release here. The Re-Fed, RC-FCL, SPECIAL server and pFedDIL checks exercise the [pinned NCCL benchmark](https://github.com/YichenLi-Hust/NCCL/tree/6788abc122f801d9eb4939e0de0717e95ab43040). The separate PACS training script reconstructs SPECIAL from the paper. No result on this page selects standardized benchmark settings.

## GLFC

[Table 1](https://openaccess.thecvf.com/content/CVPR2022/html/Dong_Federated_Class-Incremental_Learning_CVPR_2022_paper.html) reports 66.9% mean accuracy and 50.0% at task ten for CIFAR-100, over seeds 2021, 2022 and 2023. See the [earlier arithmetic check](REMAINING.md#glfc-special-and-pfeddil) for a separate ablation issue. The [official PyTorch release](https://github.com/conditionWang/FCIL/tree/11e161a9d57ecd14126201b7bd9a424137749ee5) recommends Python 3.6, PyTorch 1.2.0 and torchvision 0.4.0. It leaves NumPy unpinned.

### Release and paper settings

[Supplement A.2](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Dong_Federated_Class-Incremental_Learning_CVPR_2022_supplemental.pdf) specifies ten tasks, 10 rounds per task, ten clients per round, 20 local epochs and a pool growing from 30 to 120 clients. These agree with the defaults. Each client samples six of ten current classes. Other settings differ.

| Component | Paper | Pinned release |
|---|---|---|
| Client perturbation | SGD, 100 iterations at 0.1 | [50 at 0.2](https://github.com/conditionWang/FCIL/blob/11e161a9d57ecd14126201b7bd9a424137749ee5/src/GLFC.py#L297-L326) with the default base rate |
| Server reconstruction | L-BFGS, 200 iterations at 1.0 | [250 outer iterations at 0.1](https://github.com/conditionWang/FCIL/blob/11e161a9d57ecd14126201b7bd9a424137749ee5/src/ProxyServer.py#L20-L107). Inner optimizer evaluations can differ. |
| Class order | Same as iCaRL | Numeric CIFAR-100 blocks. No explicit permutation found. |
| Initialization | Three specified seeds | [The extractor is constructed before seeding](https://github.com/conditionWang/FCIL/blob/11e161a9d57ecd14126201b7bd9a424137749ee5/src/fl_main.py#L15-L30). |

The offline trace executes the pinned [client train method](https://github.com/conditionWang/FCIL/blob/11e161a9d57ecd14126201b7bd9a424137749ee5/src/GLFC.py#L110-L156) with actual SGD and an empty iterator that records the rate each epoch. No examples or gradients enter this trace. The release recreates SGD at every round. Reading the paper's reductions as persistent within a task, **500 of 2,000 epoch positions differ** across 100 calls. This measures the schedule, independent of client sampling.

| Zero-based epochs in a task | Paper interpretation | Observed |
|---|---:|---:|
| 0–99 | 2 | 2 |
| 100–119 | 0.4 | 0.4 |
| 120–149 | 0.4 | 2 |
| 150–159 | 0.08 | 0.08 |
| 160–179 | 0.08 | 2 |
| 180–199 | 0.016 | 0.016 |

### GPU launch

The [notebook builder](diagnostics/build_glfc.py) reads the pinned Python files from Git and preserves their bytes in a temporary directory. The first launcher assumed a missing Kaggle temporary parent existed and stopped before GLFC. That was our setup error. The corrected launcher uses the runtime temporary directory, verifies the CIFAR-100 training split via torchvision and invokes the original entry point once per paper seed with an eight-minute per-process limit. Only if all three fail at the NumPy length check does a separate process dispatch training data directly to the release's train-item accessor and use the length of its training array. It stops after one client, before prototype sharing or aggregation.

**Outcome.** On the free Kaggle Tesla T4, each seed reached the first client draw and failed in [iCIFAR100.__len__](https://github.com/conditionWang/FCIL/blob/11e161a9d57ecd14126201b7bd9a424137749ee5/src/iCIFAR100.py#L86-L103). NumPy 2.1.3 cannot compare the (3000, 32, 32, 3) array to an empty list by broadcasting. All three subprocesses exited with code 1 and zero completed rounds. This is a release compatibility issue in the modern environment. Whether the historical stack failed is unknown.

The separate seed-2021 client used six classes and completed 480 CUDA batches, or 60,000 example presentations in 20 epochs, with all recorded losses finite. The compatibility change preserves training item selection for this client. It leaves the published optimizer, class-order and reconstruction discrepancies unresolved. **Stop here without an accuracy claim.** No global evaluation, forgetting score or estimate of the accuracy gap follows from this run.

The [GPU record](diagnostics/glfc_gpu.json) separates native results from the diagnostic and includes versions and client draws. The compact export has SHA-256 `fca31dd2a4f6138eaefa0578f5281d6c1886ee8831ffd8a548d5397be9f7f344`. The public copy differs only in whitespace.

## Re-Fed

[Equations 4–5](https://openaccess.thecvf.com/content/CVPR2024/html/Li_Towards_Efficient_Replay_in_Federated_Incremental_Learning_CVPR_2024_paper.html) score each example by summing squared gradient norms divided by the one-based update number. [Appendices C–E](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Li_Towards_Efficient_Replay_CVPR_2024_supplemental.pdf) specify 40 scorer epochs and favor early updates. Table 10 reports 25.61% on CIFAR-100 versus 24.88% for equal weighting. Its late ablation reverses the early ordering. The NCCL survey adapter in `survey/strategies.py` instead multiplies unsquared norms by the one-based epoch. Its default scorer runs five epochs. Increasing the epoch count alone leaves the ranking formula unchanged.

We recorded 2,560 per-example gradient norms from that adapter using a seed-0 linear 3,072-to-100 classifier on the first 64 training images in torchvision order, HWC pixels divided by 255. One full batch per epoch equates epoch and update indices. SGD used rate 0.01, zero weight decay and mixing 0.5. We held the entire optimizer trajectory fixed while rescoring.

- The reconstructed adapter ranking exactly recovered its top 16. Both formulas kept the same 16 in different orders.
- **22 of the 63 nontrivial capacities** changed membership. At capacity eight, the adapter kept image 62 where the paper rule kept 41. Changing the time weights alone produced the same list of affected capacities.
- The [paper target](REMAINING.md#re-fed) uses ResNet-18 and memory 1,000. This controlled sample cannot quantify that accuracy gap. Resolve the scorer and personalized update before using the adapter. Its provenance does not establish how the authors ran the paper.

## RC-FCL

[Page 5 and Eq. 5](https://proceedings.mlr.press/v306/su26l.html) use a threshold of 0.4 and ε = 0.05. The printed minimum subtracts ε times the sum of T log T. The NCCL solver adds that term to get a convex objective, then the trainer uses only the transport cost from the resulting plan. The sign and the scalar passed to thresholding are separate choices.

We passed two samples per side through `RCFCLTrainer.detect_drift` with identity features. Each pair lies on one coordinate axis centered at (0.5, 0.5), at offsets ±√0.19. The other pair uses the perpendicular axis. All four squared distances are 0.38. For uniform marginals the printed minimum occurs at a scaled permutation, with entropy log 2. The printed score is 0.38 + 0.05 log 2 = **0.414657**, giving a positive margin of 0.014657. The trainer returned **0.38**, margin zero. This changes the drift decision on this input. The historical implementation and the [drift distribution](REMAINING.md#rc-fcl) remain unresolved.

## pFedDIL

[Equations 4, 6–7 and Table 3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6262_ECCV_2024_paper.php) describe thresholded reuse and inference within a client. The NCCL survey default for DomainNet is 0.5 against 0.8 in Table 3. An explicit threshold can fix that configuration. The evaluation also averages probabilities across clients.

In a controlled example, client A assigns probability 0.7 to the first class after combining 0.9 and 0.1 with normalized weights 0.75 and 0.25. The adapter matches this value for A alone. Adding client B with probability 0.1 changes the pooled output to 0.4 and reverses the prediction. Keep client-level scores before any across-client averaging. No measured DomainNet accuracy is implied.

## SPECIAL

[Algorithm 1 and Eq. 6](https://proceedings.mlr.press/v306/xu26af.html) average participating clients uniformly, interpolate with step 1/i and blend with the preceding task's fixed anchor after task one. The NCCL implementation agreed with direct evaluation on 80 scalar updates (four tasks, 20 rounds, λ = 0.40, anchor 1, client mean 3) to within 5 × 10⁻¹⁶.

### VLCS evaluation

For a shared fixed test set of n images per domain across nine methods and three seeds, ordinary per-example accuracy must be an integer multiple of 1/(3n). We allowed rounding either way at a half unit of the fourth decimal and enumerated n against all nine Table 10 rows. The smallest possible denominators in domain order are 1,762, 2,244, 1,838 and 2,241 images. The sum of **8,085** exceeds the **7,486** images in Appendix F.1. The shared fixed-denominator interpretation fails. Different split sizes, aggregation or reporting could explain this. No error in a particular score follows from this test.

### PACS training protocol

The [independent runner](special/special_pacs.py) targets Table 1 ACC **45.29 ± 0.92%** and BWT **−11.66 ± 1.13 points**. Table 11 gives final domain scores 37.61, 42.55, 52.53 and 48.48 percent. The main text and Appendix F.2 agree on 30 rounds per domain. Table 6 lists 20. We use 30. The method uses eight clients, four selected uniformly per round, α = 0.3, five epochs, batch 32, λ = 0.05 and seeds 25, 225, 2025. The global step is 1/i. Local SGD starts at 0.001 and decays by 0.96 every five epochs.

Assumptions for this reconstruction are fixed before scoring. We use [Li et al.'s PACS](https://arxiv.org/abs/1710.03077) from [Flower's pinned dataset](https://huggingface.co/datasets/flwrlabs/pacs/tree/394113073258ead631f617d2e13bb377c0715c4b) in Table 11 order. Hold out a seeded 20% within each domain and class, rounded to the nearest image. Assign each remaining image once by per-class Dirichlet proportions and multinomial counts. Retain the same test indices across later evaluations within a seed. Test sizes are 786 Sketch, 469 Cartoon, 333 Photo and 410 Art Painting.

Use a randomly initialized torchvision ResNet-18 with a shared seven-class head, 224 × 224 bilinear RGB resize, ImageNet normalization, no augmentation, no momentum or weight decay, and restart the local rate at each task. Average floating batch normalization buffers and take the maximum integer batch counter. Apply the server step and anchor to trainable parameters. Score the unmasked head at task ends. Eq. 10 uses equal final domain weights for accuracy and the average final-minus-initial change over the first three domains for BWT. The [tests](../tests/test_paper_protocols.py) check the update, partitions and score calculation.

### PACS training results

[Training log counts](special/special_log.json) · [Combined seed records](special/special_pacs.json) · [Independent calculation](special/report_special.py) · [Exact training revision](https://github.com/nyla111/afcl-baselines/blob/6e577881ac9319d102c110d09ec381d565f6d787/reproduction/special_pacs.py)

**The three-seed run missed Table 1 accuracy by 19.98 percentage points.** Mean backward transfer was 1.21 points less negative than reported. This is an independent paper reconstruction. The separate standardized benchmark is unchanged.

The private Kaggle run used the free T4 pair for seeds 25 and 225 in parallel, followed by seed 2025. Version 1 finished in 1 h 35 min 22 s. All seeds completed 120 rounds each. We verified the saved records against the three final log entries, replayed all 360 client draws (1,440 client updates) and rebuilt the 12 partitions from the checksum-verified PACS file. Every split hash matched. The training environment used PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130 and NumPy 2.1.3.

| Seed | Final ACC | BWT, points | Mean when each of the first three domains was first learned |
|---|---:|---:|---:|
| 25 | 24.43% | −12.45 | 35.43% |
| 225 | 24.02% | −9.63 | 32.47% |
| 2025 | 27.47% | −9.26 | 36.46% |
| Reconstruction, mean ± sample SD | 25.31 ± 1.89% | −10.45 ± 1.75 | 34.78% |
| Paper, three seeds | 45.29% | −11.66 | Approximately 55.89% implied by Tables 1 and 11 |

All three seeds fall short **at acquisition**. Eq. 10 gives the mean initial accuracy of the first three tasks by subtracting BWT from their mean final accuracy. The paper implies (37.61 + 42.55 + 52.53) / 3 + 11.66 = 55.89%. Our corresponding mean was 34.78%, a gap of about 21.11 points. This rules out forgetting alone as an explanation for the low final score. The data do not isolate which reconstruction choices account for the discrepancy. No verified original training release was available.

| PACS domain | Immediately after training | Final | Paper Table 11 final | Final difference, points |
|---|---:|---:|---:|---:|
| Sketch | 36.30% | 19.25% | 37.61% | −18.36 |
| Cartoon | 34.12% | 23.03% | 42.55% | −19.52 |
| Photo | 33.93% | 30.73% | 52.53% | −21.80 |
| Art Painting | 28.21% | 28.21% | 48.48% | −20.27 |

Each entry in the triangular matrices is a correct count and test size, evaluated on all seen domains after a task. The verifier recomputes scores as exact fractions and checks the floating-point values in the log. Run `python -m reproduction.special.report_special` offline to compare the logs with the saved records and replay the draws. With PyArrow installed, add `--data .working/pacs.parquet` to rebuild every split using the original [PACS Parquet file](https://huggingface.co/datasets/flwrlabs/pacs/blob/394113073258ead631f617d2e13bb377c0715c4b/data/train-00000-of-00001.parquet).

## Rerun

Use the root environment with a torchvision CIFAR-100 cache. No training data or generated notebook belongs in Git. Review the pinned source before executing it. The GPU notebooks require Internet for the public datasets and a CUDA runtime with the relevant libraries, including PyArrow for PACS.

```bash
python -m afcl prepare
git clone --no-checkout https://github.com/conditionWang/FCIL.git .working/rel_glfc
python -m reproduction.diagnostics.protocol_checks --data .working/cifar100
python -m reproduction.special.report_special
python -m reproduction.diagnostics.build_glfc .working/GLFC_Release.ipynb
python -m reproduction.special.build_special .working/SPECIAL_PACS.ipynb
```

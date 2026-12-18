# LoRM, CA²FL and FADAS reproduction notes

17 December 2026 · [Progress overview](PROGRESS.md) · [Release checks](diagnostics/release_checks.json) · [CA²FL training checks](ca2fl/ca2fl_checks.json) · [Figure readings](diagnostics/plot_checks.json)

**CA²FL completed two 500-round ResNet-18 runs with substantial accuracy gaps. FADAS matched all three published large-delay statistics.** The tests below use each paper's settings where available. None changes the common benchmark.

## FADAS

[Paper, §6.3 and Figure 1(a)](https://proceedings.mlr.press/v235/wang24bv.html) describes the maximum reported delay among accepted clients each round. We replayed the official [base runner](https://github.com/yujiaw98/FADAS/blob/8c4df2367b1b4ef485d0334e19335260a8547417/asyncfl_forward.py#L152-L228) and [delay-adaptive runner](https://github.com/yujiaw98/FADAS/blob/8c4df2367b1b4ef485d0334e19335260a8547417/g_delay_adaptive.py#L152-L231) for 500 rounds each, using seed 42, scale 1 and the release's 3:2:1 Dirichlet parameters for client speed groups. Both runners gave the same client and delay trace within each case.

| Case | Clients / active / buffer | Speed group sizes | Mean of round maxima | Median | Maximum |
|---|---|---|---:|---:|---:|
| Large, published | 50 / 25 / 5 | — | 10.89 | 6 | 127 |
| Large, release replay | 50 / 25 / 5 | 29 / 14 / 7 | 10.888 | 6 | 127 |
| Mild, release replay | 100 / 20 / 10 | 57 / 27 / 16 | 3.098 | 3 | 5 |

**Why we paused.** The released code sometimes starts a client from the preceding global model but subtracts the current global parameters from the result and timestamps the job with the current round. A client that does no work should return a zero delta with respect to its starting model. We set the global model to the round index, advanced it by one each round and made the client return its input unchanged. At zero-based dispatch 1, client 20 received 0, got timestamp 1 and submitted −1. Both runners failed this control.

| Case | Nonzero deltas / job starts per runner | First affected acceptance (round, client) | Reported lag / actual version lag |
|---|---:|---|---|
| Large | 1,996 / 2,520 | 2, 7 | 1 / 2 |
| Mild | 4,491 / 5,010 | 1, 20 | 0 / 1 |

These counts cover all starts, including jobs still pending at the cutoff. For accepted jobs we also measured lag directly by subtracting the version received by each client from the acceptance round. The release timestamp understated the lag by one in **1,979 of 2,500** large-delay acceptances and **4,481 of 5,000** mild-delay acceptances. The maximum lag in each round therefore has different statistics depending on the clock used.

| Model version at pull | Mean of round maxima | Median | Maximum |
|---|---:|---:|---:|
| Large | 11.712 | 6.5 | 128 |
| Mild | 4.034 | 4 | 6 |

The paper match is specific to the release timestamps. The replay substitutes scalar clients and does not execute the optimizer or establish the effect on accuracy. A correction would need to retain each job's pull version for the delta and lag. That would change the released execution, so we left both runners untouched.

**Open targets.** Tables 2 and 4 report mean CIFAR-10 ResNet-18 accuracy over the last five rounds. For Dirichlet 0.1 and 0.3 respectively, base FADAS reports 72.00 ± 0.94% and 73.27 ± 1.37% under large delays, and 77.68 ± 2.32% and 82.93 ± 0.81% under mild delays. Keep FADASda separate.

## LoRM

[Table 1 and Appendix D.2](https://proceedings.iclr.cc/paper_files/paper/2025/file/d79b8c42f61b51722992705022134ef3-Paper-Conference.pdf) and the [official commands](https://github.com/aimagelab/fed-mammoth/blob/6d57b5d361f743f3ff0cd1371409bd7a1158de64/README.md#L74-L83) specify the same ranks. Two learning rates differ. Both matrix-specific overrides are disabled, so [the optimizer configuration uses the shared rate](https://github.com/aimagelab/fed-mammoth/blob/6d57b5d361f743f3ff0cd1371409bd7a1158de64/_models/lorm.py#L99-L108).

| CIFAR-100 β | Paper final average accuracy | Rank | Paper rate | Command rate | Ratio |
|---|---:|---:|---:|---:|---:|
| 0.5 | 86.95% | 1 | 0.0003 | 0.003 | 10× |
| 0.1 | 81.75% | 16 | 0.0001 | 0.0003 | 3× |
| 0.05 | 82.76% | 16 | 0.0005 | 0.0005 | 1× |

The release uses ViT-B/16 (`vit_base_patch16_224.augreg_in21k`), ten clients, full participation, ten tasks, five rounds per task, five local epochs and batch size 16. The default seed 42 alone cannot establish the paper's three-seed average.

The [CIFAR-100 loader](https://github.com/aimagelab/fed-mammoth/blob/6d57b5d361f743f3ff0cd1371409bd7a1158de64/_datasets/seq_cifar100.py#L9-L78) includes a random resized crop after a 224-pixel base resize. Appendix B.1 describes resizing, flipping and normalizing for training. The loader also resizes test inputs to 224 before applying the 256 resize and center crop. The [server queries CUDA device 0](https://github.com/aimagelab/fed-mammoth/blob/6d57b5d361f743f3ff0cd1371409bd7a1158de64/_models/lorm.py#L246-L255) even after moving to CPU.

**Decision.** Pause before training. The rate and transform differences are source discrepancies. CPU availability is a separate local constraint. Using the appendix settings would preserve the LoRM aggregation method but would require a separately labeled paper reconstruction. Confirm preprocessing, seeds and the training revision before comparing final accuracy.

**EuroSAT cross-check.** At β = 1.0, Table 2 gives 84.23% and Table 4's full LoRM ablation gives 77.37%. Figure 3's alternating curve ends near 80.44%. These may be different runs or aggregations. No single value is substituted for the others.

## CA2FL

We could not verify a public author release from the [paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/464c70add1e8119c4301de4e1dde17b4-Paper-Conference.pdf) or the [first author's publication links](https://yujiaw98.github.io/). The [implementation](ca2fl/ca2fl.py) is our reconstruction of Algorithm 2. Any differences in the reconstructed pipeline remain our responsibility until independently resolved.

**CIFAR-100.** Table 2 reports ResNet-18 mean test accuracy and standard deviation across the final five rounds. The small classifier used for the 500-round checks was trained on real images with 4 × 4 pooled RGB features and a constant feature. The test split stayed unused.

| Dirichlet α | Published accuracy | Rows per client | Training example visits | Accepted updates | Cache reuses | Maximum absolute update error |
|---|---:|---:|---:|---:|---:|---:|
| 0.1 | 59.50 ± 0.24% | 222–850 | 4,977,700 | 5,000 | 4,900 | 0 |
| 0.01 | 37.30 ± 0.26% | 21–1,412 | 4,900,742 | 5,000 | 4,900 | 0 |

Each buffer uses the pre-update mean of all 100 cached deltas plus the mean change for ten contributors. We compared the running sum with a dense calculation of Equation 4.1 after casting both directions to float32 at all 1,000 buffer boundaries. The independent [SGD test](../tests/test_ca2fl.py) covers momentum, weight decay and a short final minibatch. The mean pull lag was 1.9924 rounds and the maximum was 7 for both splits.

We also trained ResNet-18 for two local epochs on the first scheduled client (49) of each split. Both updates were finite and all batch normalization counters matched the optimizer step counts. No server accuracy can be inferred from them.

| α | Training images | Optimizer steps | L2 norm of parameter change |
|---|---:|---:|---:|
| 0.1 | 300 | 12 | 1.33269 |
| 0.01 | 495 | 20 | 2.01058 |

- **Paper settings.** 100 clients, 20 concurrent, buffer 10, two local epochs, batch 50, SGD with momentum 0.9, weight decay 0.0001 and learning rates 0.01 local and 1 global (Table 11).
- **Reconstruction choices.** Seed 0, classwise Dirichlet plus multinomial counts over all 50,000 training rows. Reject empty clients and redraw the complete partition. The splits required one and two draws respectively. Keep client speed groups fixed at 80/10/10, draw durations from the three Table 9 setting 1 intervals with a common unit base time, exclude duplicate contributors per buffer and dispatch before applying the tenth arrival. The paper's actual per-client runtime measurements were unavailable.
- **Model choices.** For ResNet-18 we use a CIFAR-sized 3 × 3 stem without max pooling, standardized channels without augmentation and fresh client batch normalization statistics. The full runner averages accepted floating-point buffers for evaluation. These choices and the end-to-end evaluation path remain unverified against an author implementation.

**Separate CIFAR-10 discrepancy.** ResNet-18 Figures 2(b) and 3 yield the same approximate means over the last five plotted positions. At α = 0.1 we read 73.50% versus 68.37% in Tables 1 and 5 (+5.13 percentage points). At α = 0.3 we read 83.70% versus 83.79% (−0.09 points). One of the five vertices per curve required linear interpolation. Both figures may use the same underlying data. Smoothing or different seeds could affect the comparison. These readings are neither new training results nor evidence of a software defect.

### Round one checkpoints

On 17 December 2026 free Colab rejected both T4 and TPU requests at the account usage limit. The CPU fallback completed the first server update for each 500-round ResNet-18 run. We used seed 0 and PyTorch 2.14.1+cpu, torchvision 0.29.1+cpu and NumPy 2.4.6. The training partitions and schedule hashes agree with the earlier CPU checks. The runtime loaded the test split but made no test predictions.

| α | Accepted clients | Training example visits | Seconds through client 10 | Server update L2 norm |
|---|---:|---:|---:|---:|
| 0.1 | 10 | 9,514 | 790.5 | 0.737672 |
| 0.01 | 10 | 8,902 | 767.7 | 0.762359 |

Both 628,332,412-byte files were downloaded and verified against SHA-256 digests computed on Colab. The [offline verifier](ca2fl/verify_ca2fl_round.py) recomputed the cache sum and server state exactly from the starting model and saved deltas. [Aggregate results](ca2fl/ca2fl_round1.json) include provenance and norms. The private checkpoint files stay outside Git.

Client 49's update norms were 1.325240 and 1.994713 on Colab, versus 1.33269 and 2.01058 on the earlier local CPU stack. The partition, example counts and schedule agree. Exact numerical equivalence between the two environments is unresolved. The runs continue from the Colab states. No old update was substituted.

For a private resumption, run `python -m reproduction.ca2fl.verify_ca2fl_round CHECKPOINT_DIRECTORY` and `python reproduction/ca2fl/build_ca2fl_notebook.py CA2FL_Resume.ipynb`. The [builder](ca2fl/build_ca2fl_notebook.py) packages the training code and the two expected checksums, with no embedded weights or credentials. It checks for a GPU and verifies both input files before training. The [runner](ca2fl/ca2fl.py) also supports `--resume`, `--checkpoint` and `--stop-after`. Use a fresh destination for each segment and retain the planned 500 rounds. Each checkpoint contains the model, live pull history, client cache, running sum, protocol and trace. Later minibatches are regenerated from the seed, round and client. The full metric uses rounds 496–500 only. Report both sample and population deviations until the paper's convention is resolved.

### GPU continuation

The private Kaggle version 2 batch completed both runs in 4 h 6 min 23 s on the free T4 ×2 allocation. The [original runner](https://github.com/nyla111/afcl-baselines/blob/5453da24684915f2ad019c6ffdbb57f94f4fa313/reproduction/ca2fl.py) used one CUDA device and PyTorch 2.11.0+cu130 with NumPy 2.1.3. Both checkpoint hashes matched before training. For α = 0.1, the final client at round 2 was 86 with 850 examples. The first observed GPU checkpoint was round 25 with 10,150 example visits and an update norm of 0.749345. The rolling snapshots saved with both completed jobs contain round 475. The original CPU checkpoints remain separate.

**Results for seed 0.** Each split trained for 500 rounds including round 1 on CPU, with 5,000 accepted updates from 100 clients. All 1,000 recorded buffers matched the planned participant IDs, pull versions and example counts. The [independent report](ca2fl/report_ca2fl.py) verified the evaluation window and recomputed the following results from 10,000 test images per round. The [saved aggregates](ca2fl/ca2fl_full.json) include hashes of the local JSON trace copies, each stored with a trailing newline.

| α | Correct predictions in order, rounds 496–500 | Mean | Population SD | Sample SD | Paper mean ± SD | Observed minus paper |
|---|---|---:|---:|---:|---:|---:|
| 0.1 | 3,543 / 3,415 / 3,466 / 3,298 / 3,361 | 34.166% | 0.844 pp | 0.943 pp | 59.50 ± 0.24% | −25.334 pp |
| 0.01 | 1,529 / 1,287 / 1,096 / 949 / 485 | 10.692% | 3.508 pp | 3.922 pp | 37.30 ± 0.26% | −26.608 pp |

The deviations measure variation over the last five rounds of one trajectory. They do not measure variation across seeds. For α = 0.01 the last five scores declined from 15.29% to 4.85%. The verified schedule and arithmetic rule out a wrong scoring window as an explanation. The unresolved model, normalization, partition and timing choices above still prevent attribution to the paper.

### Batch normalization sensitivity

**Our evaluation choices affect accuracy.** In the first run, each client reset its batch normalization (BN) statistics and updated them on its own data. The server averaged the floating-point buffers of only the ten most recent contributors for evaluation. We tested that convention after observing the accuracy gap. This follow-up is exploratory.

We replayed rounds 476–500 from each original round-475 checkpoint, then compared two copies of each global model in rounds 496–500. The control retained the original evaluation. The [diagnostic](ca2fl/ca2fl_bn.py) recomputed only BN statistics on a separate copy, using 50 batches of 100 unlabeled training images from a seed-0 permutation. The IDs and order were fixed across splits and rounds. All trained parameters were identical within each pair. Test images did not contribute to the statistics.

| α | Replay control | Pooled training BN | Paired change | Remaining gap below paper |
|---|---:|---:|---:|---:|
| 0.1 | 34.178% | 38.982% | +4.804 pp | 20.518 pp |
| 0.01 | 10.830% | 21.078% | +10.248 pp | 16.222 pp |

The change was positive in all ten pairs. Centralized access to 5,000 training inputs changes the federated data policy. **Keep the original 34.166% and 10.692% as the primary observations.** Neither the diagnostic scores nor the controls replace them. There is no evidence that the authors used this calibration procedure. Without an identified author implementation, the remaining discrepancy cannot be attributed to a release defect.

The [trace comparison](ca2fl/report_ca2fl_probe.py) verified identical first 475 rows, all client IDs, pull versions and per-round image counts. The replay did not reproduce the exact numerical trajectory. No update norm matched exactly over the last 25 rounds in either split. The largest absolute norm differences were 0.00659 and 0.09862 respectively. The replay means using the original evaluation differed by +0.012 and +0.138 pp. We did not isolate the source of this numerical variation. The paired changes above use only the replay controls.

[Counts and paired differences](ca2fl/ca2fl_paired.json) · [Private notebook builder](ca2fl/build_ca2fl_probe.py)

To repeat the diagnostic, build a separate notebook with `python -m reproduction.ca2fl.build_ca2fl_probe CA2FL_BN_Check.ipynb` and attach the four original output files as private inputs. The runner expects the recorded round-475 checkpoint sizes. To verify the saved evidence, put both original final JSON files and both diagnostic JSON files in the same directory and run `python -m reproduction.ca2fl.report_ca2fl_probe DIRECTORY`. Recorded file hashes refer to the local JSON copies with a trailing newline.

## Verify

Use Python 3.12 and the [CPU dependencies](../requirements.txt) from the repository root. The [source check](diagnostics/release_checks.py) verifies Git blob hashes before executing selected FADAS scheduling statements in a controlled environment. The [plot check](diagnostics/plot_checks.py) verifies the paper hashes before reading vector paths. Use fresh ignored directories for these commands.

```bash
git clone --no-checkout https://github.com/aimagelab/fed-mammoth.git .working/lorm
git clone --no-checkout https://github.com/yujiaw98/FADAS.git .working/fadas
python reproduction/diagnostics/release_checks.py
python -m pip install pymupdf==1.26.7
curl -fL https://proceedings.iclr.cc/paper_files/paper/2024/file/464c70add1e8119c4301de4e1dde17b4-Paper-Conference.pdf -o .working/ca.pdf
curl -fL https://proceedings.iclr.cc/paper_files/paper/2025/file/d79b8c42f61b51722992705022134ef3-Paper-Conference.pdf -o .working/lo.pdf
python reproduction/diagnostics/plot_checks.py
python -m unittest discover -s tests -v
```

For the two training traces and the first-client ResNet-18 checks, use the following commands. The results directory retains the local traces. [Summary verification](ca2fl/ca2fl_checks.py) checks the event and partition hashes and compares with the recorded CPU results. Floating-point norms can vary across machines.

```bash
python reproduction/ca2fl/ca2fl.py --download --alpha 0.1 --output results/ca2fl_0.1.json
python reproduction/ca2fl/ca2fl.py --alpha 0.01 --output results/ca2fl_0.01.json
python -m reproduction.ca2fl.ca2fl_checks
```

To repeat full training from scratch use `--model resnet18`, a suitable device and a separate output file for each split. It needs approximately five million training example visits per setting plus a cache of 100 parameter deltas.

Use the [independent report](ca2fl/report_ca2fl.py) on each completed trace. It checks 500 rounds, all scheduled clients and pull versions, the first update norm and total example visits. It also checks that only rounds 496–500 have test counts and recomputes the statistics from those counts. A positive gap means the observed mean exceeds the published mean. A successful trace check does not validate the reconstruction assumptions.

```bash
python -m reproduction.ca2fl.report_ca2fl ca2fl_010_final.json ca2fl_001_final.json
```

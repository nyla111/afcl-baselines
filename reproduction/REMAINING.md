# Checks on eight further baselines

17 December 2026 · [Dashboard](PROGRESS.md) · [Recorded checks](remaining_checks.json) · [Verification script](remaining_checks.py)

The numbers below distinguish arithmetic using printed rows, tests of released code and data allocation. None is a fresh trained accuracy. No benchmark settings were selected from them.

## Source and protocol checks

### RC-FCL

[Table 1](https://proceedings.mlr.press/v306/su26l.html) gives CIFAR-100 accuracy / forgetting of 35.23 / 29.65 for IID, 32.01 / 35.24 for α = 0.5 and 29.77 / 37.59 for α = 0.1. The experiment uses 10 tasks, 20 clients, 40% active, 100 rounds per task, 20 local epochs and a ResNet-18 classifier. Evaluation uses the post-drift distribution.

We ran the [NCCL data implementation](https://github.com/YichenLi-Hust/NCCL/tree/6788abc122f801d9eb4939e0de0717e95ab43040) on the CIFAR-100 training split with seed 0. It allocates disjoint shards in advance for future recurrences. Its default selects half the clients for drift at each of nine boundaries, with onset at round indices 0–50. For each stage we counted assigned rows subject to a transformation at round index 99, including persistent transforms. Each original training index appeared once and all 200 client-stage assignments were nonempty in each partition.

| Partition | Smallest / largest client-stage | Transformed rows of 50,000 |
|---|---:|---:|
| IID | 83 / 375 | 8,783 |
| α = 0.5 | 25 / 801 | 8,377 |
| α = 0.1 | 11 / 1,095 | 8,916 |

The 90 client events per run count repeat participation. These are allocation counts before client selection. The drift rate, withheld shards, onset distribution and client-weighted test mixture are implementation choices. Resolve them before comparing this protocol with the paper.

### FedCBDR

[Table 2](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d611d06e3207330555fbc10810e70163-Abstract-Conference.html) reports CIFAR-100 results of 46.40%, 49.76% and 52.06% for five tasks and β = 0.1, 0.5 and 1.0 respectively, across three seeds. The [NeurIPS supplement](https://proceedings.neurips.cc/paper_files/paper/2025/file/d611d06e3207330555fbc10810e70163-Supplemental-Conference.zip) has exactly the same entry point as [revision 33b2754](https://github.com/qizhuang-qz/FedCBDR/blob/33b27549950a6c2a3962a4ea2f0ad92ee8743ec0/main.py#L5-L13). Eight of nine unconditionally imported method modules are absent from both distributions. The [machine-readable report](remaining_checks.json) lists them. Pause at import. This says nothing about the private training revision.

### TARGET

[Table 2](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_TARGET_Federated_Class-Continual_Learning_via_Exemplar-Free_Distillation_ICCV_2023_paper.html) gives CIFAR-100 non-IID β = 0.5 accuracy / forgetting of 33.33% / 0.27 for five tasks and 20.71% / 0.29 for ten tasks over three runs. [Line 8](https://github.com/zj-jayzhang/Federated-Class-Continual-Learning/blob/78cb9c05eea2555c33c0b83391811c3bb1ef059c/methods/target.py#L8) imports `models.base`. This release ships `methods/base.py` and has no project `models` directory. Pause the full runner.

We also replayed the isolated NumPy partition function on balanced task labels, 500 per class, with seeds 0–19. The [synthetic loader and paired iteration](https://github.com/zj-jayzhang/Federated-Class-Continual-Learning/blob/78cb9c05eea2555c33c0b83391811c3bb1ef059c/methods/target.py#L615-L701) limit each later local epoch to the shorter loader. With five clients, 8,000 synthetic images and a real batch size of 128, the cap is 2,048 or 1,024 real rows per client. For each partition we summed excess rows across the five clients.

| Tasks | β | Partitions with skipped rows | Mean skipped per epoch | Maximum |
|---|---|---:|---:|---:|
| 5 | IID | 0/20 | 0 | 0 |
| 5 | 1.0 | 20/20 | 174.45 | 534 |
| 5 | 0.5 | 19/20 | 253.95 | 657 |
| 10 | IID | 0/20 | 0 | 0 |
| 10 | 1.0 | 20/20 | 245.45 | 549 |
| 10 | 0.5 | 20/20 | 305.10 | 628 |

These are controlled partition draws. They do not establish which rows the original authors used. Cycling the synthetic loader would change local work.

### FedWeIT

[Table 2](https://proceedings.mlr.press/v139/yoon21b.html) reports 84.11% accuracy, 0.00 forgetting and 0.37 GB client-to-server traffic per task on NonIID-50. The text describes a 30% shared parameter payload. The [defaults](https://github.com/wyjeong/FedWeIT/blob/83c0bcd10b4934abe3af3a9b6d2e5b77566b9567/config.py) use client sparsity 0.3. The [sender](https://github.com/wyjeong/FedWeIT/blob/83c0bcd10b4934abe3af3a9b6d2e5b77566b9567/modules/federated.py#L202-L216) keeps mask magnitudes strictly above the value at zero-based index floor(0.3 × width).

Applying this rule to distinct magnitudes and nonzero shared weights of the released LeNet retains 2,085,975 of 2,986,500 weights (69.85%). For five clients, 20 rounds and float32 weights alone that is 0.83439 decimal GB. Ties, pre-existing zeros, masks, adaptive tensors and serialization affect actual traffic. Pause until the effective trained sparsity and accounting convention are known. We did not change the threshold.

## Printed results

### GLFC, SPECIAL and pFedDIL

The following checks average displayed values within a single row. Rounding in both the inputs and reported mean can cause small deviations. The code flags differences above one unit of the last printed decimal.

| Source | Setting | Calculated mean | Printed mean |
|---|---|---:|---:|
| [GLFC Table 1](https://openaccess.thecvf.com/content/CVPR2022/html/Dong_Federated_Class-Incremental_Learning_CVPR_2022_paper.html) | CIFAR-100, 10 tasks | 66.92% | 66.9% |
| GLFC Table 1 | Same, without CGC | **64.73%** | **60.1%** |
| GLFC Table 2 | ImageNet-Subset | 56.99% | 57.0% |
| GLFC Table 3 | TinyImageNet, first ten tasks | 54.93% | 54.9% |
| [SPECIAL Tables 1–2](https://proceedings.mlr.press/v306/xu26af.html) | VLCS, α = 0.3, four domains | 54.9225% | 54.92% |
| [pFedDIL Tables 1–3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6262_ECCV_2024_paper.php) | Digit-10 top-1 | 89.275% | 89.28% |
| pFedDIL | Office-31 top-1 | 46.1733% | 46.17% |
| pFedDIL | DomainNet top-10 | 51.69% | 51.69% |

GLFC's full method exceeds the without-CGC row by 2.19 percentage points using the task values, versus the printed gain of 6.8. Either the task values or their summary may differ from the intended run. Keep the original values visible. The [author release](https://github.com/conditionWang/FCIL/tree/11e161a9d57ecd14126201b7bd9a424137749ee5) is a future training candidate. SPECIAL and pFedDIL require their own domain sequences and evaluation policies.

### Re-Fed

[Tables 1 and 4](https://openaccess.thecvf.com/content/CVPR2024/html/Li_Towards_Efficient_Replay_in_Federated_Incremental_Learning_CVPR_2024_paper.html) agree on 25.61 ± 0.88% top-1 for CIFAR-100, α = 5, memory 1,000. The method uses ten 10-class tasks, 20 clients with 40% active, ResNet-18, 150 rounds per task and 20 local epochs. Preserve the final ten rounds and three trials. The two tables may refer to the same experiment. Matching the paper's memory policy and final window remains open.

## Recompute

Use the root [CPU environment](../requirements.txt). The script checks the pinned FedCBDR archive digest and uses a single reviewed, hash-checked TARGET partition function. It runs the data component from the repository's verified NCCL archive. Source trees, datasets and results stay outside Git. The printed table rows are transcribed inputs.

```bash
python -m afcl prepare
git clone --no-checkout https://github.com/qizhuang-qz/FedCBDR.git .working/rel_fedcbdr
git clone --no-checkout https://github.com/wyjeong/FedWeIT.git .working/rel_fedweit
git clone --no-checkout https://github.com/zj-jayzhang/Federated-Class-Continual-Learning.git .working/rel_target
curl -fL https://proceedings.neurips.cc/paper_files/paper/2025/file/d611d06e3207330555fbc10810e70163-Supplemental-Conference.zip -o .working/fedcbdr.zip
python -m reproduction.remaining_checks --data .working/cifar100
```

Use an existing torchvision CIFAR-100 cache for the last command. No training, test prediction or experiment tracking is performed by this script.

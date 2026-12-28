# Smoke verification

Tested on CPU with Python 3.12.16, PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu, NumPy 1.26.4 and one Torch thread per worker. The NCCL archive SHA-256 is `235d63480637c6e0aa4af14b2da0a8eeaff77708ece6cb2585c592cf44e94be8`. A clean second download and execution produced identical metrics CSV hashes for all 17 runs in this environment. These hashes can vary by platform.

| C²-AFCL synthetic profile | Seed | Dispatched | Accepted | Covered pairs | Full steps | Final partial steps | Final version |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default | 0 | 16 | 16 | 9/12 | 16 | 0 | 16 |
| Buffer 3, max staleness 0 | 0 | 16 | 14 | 9/12 | 3 | 3 | 6 |
| Default | 1 | 15 | 15 | 9/12 | 15 | 0 | 15 |
| Buffer 3, max staleness 0 | 1 | 15 | 13 | 9/12 | 4 | 1 | 5 |

At seed 0, every scheduled upload in the default case was accepted. Three client-task pairs were never dispatched. With the stress settings, terminal buffers contained 2, 2 and 1 updates, accounting for 5 of 14 accepted updates. Logging only the aggregation flag on arrival misses those three terminal steps. The stress run changes both buffer size and admissible staleness and cannot estimate an isolated treatment effect.

## Scope

The upstream data are synthetic. The tests exercise the packaged implementation with a small CNN. They do not reproduce a published result or validate convergence. The program preserves run.json, origin.json, metrics.csv, stdout.log and the upstream model in each ignored results folder. It reads only metadata and tabular outputs when checking finished runs.

Use `python -m afcl.suite --output results/fresh` and compare results/fresh/checks.json with [smoke.json](smoke.json). The recorded metric hashes cover raw CSV bytes. A matching hash does not certify model weights or generalization.

# Experiment log

Recorded 14 December 2026, Asia/Dhaka. All results below are actual saved outputs unless explicitly labeled as published or untested. No full paper benchmark or GPU job was run.

## Provenance and preservation

- Repository: [FabriDeCastelli/LAMP](https://github.com/FabriDeCastelli/LAMP).
- Full commit: **`69f6eb53316ef19296fce4fd25e0a57cb128c231`**.
- Commit date: 30 October 2026, 17:21:17 +0100; message: `Instructions, refactoring + reproducibility check`.
- Clone: `/mnt/shared/Code/AI_Memory_Retention/upstream/LAMP`; tracked-source status clean. No source, lockfile, dataset configuration or evaluation-methodology patch was applied.
- Research scripts and outputs: `/mnt/shared/Code/AI_Memory_Retention/research`.
- [provenance.json](/mnt/shared/Code/AI_Memory_Retention/research/results/provenance.json) records SHA-256 hashes for all 84 tracked upstream files, paper PDF, raw dataset, commit details and host information.
- [environment.freeze.txt](/mnt/shared/Code/AI_Memory_Retention/research/results/environment.freeze.txt) records installed packages; [install.txt](/mnt/shared/Code/AI_Memory_Retention/research/results/install.txt) retains the frozen CPU installation output.

The downloaded paper PDF was extracted and its equation page visually inspected against the text. Paper tables are reference claims, not measurements made here. Download and installation times were not instrumented; no exact durations are claimed for them.

## Hardware and environment

AMD Ryzen 7 5700X, 8 physical cores / 16 logical CPUs; about 15 GiB RAM visible. At the initial check, about 5.5 GiB was available. Linux x86_64, kernel 7.0.0-48-generic, glibc 2.43. No usable NVIDIA driver; `nvidia-smi` exited 9. CUDA availability in the installed CPU Torch build was false.

Environment: CPython 3.11.18; Torch 2.2.2+cpu; PyG 2.6.1; torch-geometric-temporal 0.54.0 from the pinned fork; torch-scatter 2.1.2+pt22cpu; torch-sparse 0.6.18+pt22cpu; NumPy 1.26.4; scikit-learn 1.9.0; graphesn 0.2.17. Both Torch intra-op and inter-op thread counts were set to one. `torch.use_deterministic_algorithms(True)` and seed-setting were enabled.

GNU `/usr/bin/time -v` measured full-process wall time and maximum resident set size (RSS). RSS includes imports, Python, tensors and native libraries; it is not model-only memory or GPU VRAM. `ru_maxrss` was also saved inside JSON before process exit; small differences from the final external peak are expected. Use the external measurements below for full-process peaks. Timing is a single observation per invocation, not a statistically controlled speed benchmark. The audit and repeated smoke were launched concurrently with each other, after training completed.

## Executed run ledger

| Run | Classification | Full process wall time | Peak RSS, MiB | Exit/status |
|---|---|---:|---:|---|
| Synthetic smoke | Successful implementation smoke test | 9.33 s | 375.31 | 0; all assertions passed |
| ChickenPox, 3 epochs | Successful partial pipeline reproduction | 10.32 s | 385.52 | 0; finite metrics and checkpoint saved |
| Saved-run audit + simple baselines | Successful supplemental evaluation | 9.06 s | 402.13 | 0; data/checkpoint checks passed |
| Synthetic smoke repeat | Successful deterministic repeat check | 8.39 s | 377.86 | 0; same numerical diagnostics |

The original command lines and resource reports are retained as [smoke.time.txt](/mnt/shared/Code/AI_Memory_Retention/research/results/smoke.time.txt), [chickenpox_3epochs.time.txt](/mnt/shared/Code/AI_Memory_Retention/research/results/chickenpox_3epochs.time.txt), [audit.time.txt](/mnt/shared/Code/AI_Memory_Retention/research/results/audit.time.txt), and [smoke_repeat.time.txt](/mnt/shared/Code/AI_Memory_Retention/research/results/smoke_repeat.time.txt). Timeout limits were 60 s for smoke/audit and 180 s for the training process; none was reached. No swaps were recorded by these process reports.

## Run 1: synthetic smoke

Seed 11; CPU; four-node undirected path represented initially by three forward edges; three snapshots; two input features; eight hidden channels; L=2; xi=1; mu=1; beta=0.1; initial gamma=0.1; epsilon=0.1; tanh. One Adam step with learning rate 0.001 and no weight decay was used to establish that parameters can change. There are no training/validation/test splits for this synthetic correctness test.

Seven groups of assertions passed: initial Gamma and weight constraints; graph-operator symmetry; dense equation equivalence; finite forward/backward and earliest-input/Gamma gradients; carry/reset behavior and node-permutation equivariance; fixed/zero damping; and link head output shape.

- Arbitrary-target loss before the one update: **0.5839370489120483**.
- Dissipation-logit task-gradient L2 norm: **0.0007294896640814841**.
- Earliest-input gradient L2 norm: **0.014423836022615433**.
- Script elapsed time including imports/setup: 8.749 s; no separate optimizer-only timing was collected.

The repeat had exactly identical loss, gradient norms, settings and checks, verified in [repeat_comparison.json](/mnt/shared/Code/AI_Memory_Retention/research/results/repeat_comparison.json). This supports same-machine repeatability for this test only; it does not prove bitwise agreement with the authors’ historical code, GPU results, all seeds or different dependency builds. Detailed outputs: [smoke.json](/mnt/shared/Code/AI_Memory_Retention/research/results/smoke.json), [smoke_repeat.json](/mnt/shared/Code/AI_Memory_Retention/research/results/smoke_repeat.json).

## Run 2: three-epoch ChickenPox training

### Settings and data

The harness loaded the ChickenPox entry of `paper/node_prediction.yaml`, retained its model/optimizer/batch size, and called the original `training.fit`. No data subset was used.

- Model: LAMP; hidden_dim=32; L=1; xi=2; beta=0.1; epsilon=0.1; mu=1; tanh; adaptive sigmoid dissipation initialized to gamma=0.01; default antisymmetric constraints enabled.
- Optimizer: Adam, learning rate 0.01, weight decay 0.0001, batch size 16.
- Seed: **11**, the first seed in the paper's explicit ChickenPox seed list.
- Training budget: **3 epochs**, replacing the upstream maximum 1,000. Patience=50 and min_delta=0.0001 unchanged; the three-epoch cap was reached.
- Criterion: MSE. Metrics: MSE and MAE. Original lowest-validation-loss checkpoint selection and original evaluation used.
- Data: 20 nodes, four input lags, scalar target, 102 raw edge entries. Of 517 snapshots: **415 train / 51 validation / 51 test**, chronologically split. There are 26 optimizer updates per epoch (25 batches of 16, one of 15), 78 total.
- Stored parameter elements: **3,809**.

Raw JSON SHA-256: `724b48cfb274b2ecbb855bdb99b970b5ef9dd3671694fa477435dc1e08293735`. The audit verified every cached feature/target against the saved raw JSON exactly, after the original four-lag construction. The supplied values have overall mean 0 and population standard deviation 1; no new normalization was performed. Cached split checksums are in [run_summary.json](/mnt/shared/Code/AI_Memory_Retention/research/results/chickenpox_3epochs/run_summary.json).

### Actual optimization measurements

| Epoch | Mean of training-batch losses | Update-loop time | Mean effective Gamma after epoch |
|---|---:|---:|---:|
| 1 | 0.7638909694 | 0.427501 s | 0.0129190795 |
| 2 | 0.6532818202 | 0.418253 s | 0.0165895727 |
| 3 | 0.6417500801 | 0.436869 s | 0.0211224724 |

Total training-epoch time: **1.282623 s**, including forward/backward and optimizer steps. Full `fit` call including validation, final evaluation and output writing: **1.798074 s**. Dataset loading/preparation: **0.138512 s**. Script-level elapsed time including imports/setup: **9.744033 s**. Full OS-measured process wall time: **10.32 s**. Import/setup costs dominate this tiny run; these timings must not be conflated.

### Scores from the selected checkpoint

| Split | MSE (= loss) | MAE |
|---|---:|---:|
| Train | 0.6337625980 | 0.5261482000 |
| Validation | 0.5802131295 | 0.5136793256 |
| Test | **0.7447159290** | **0.5379112959** |

The training score here is computed by evaluating the full training split as one sequence. It differs from the mean of training-batch losses because the latter uses reset boundaries, intermediate changing weights and an unweighted mean over batch losses. These are the original trainer's distinct quantities, not contradictory measurements.

The selected checkpoint has effective Gamma values between 0.02108949 and 0.02115947. The checkpoint, exact hyperparameters, and scores are retained as [model.pt](/mnt/shared/Code/AI_Memory_Retention/research/results/chickenpox_3epochs/model.pt), [hyperparameters.json](/mnt/shared/Code/AI_Memory_Retention/research/results/chickenpox_3epochs/hyperparameters.json), and [scores.csv](/mnt/shared/Code/AI_Memory_Retention/research/results/chickenpox_3epochs/scores.csv). Epoch summaries are in the run JSON and stdout file. Per-epoch validation losses were not separately instrumented; final validation scores come directly from the original trainer.

The paper/official table reports ChickenPox MSE **0.748 ± 0.006 over ten runs**. Our result's proximity does not demonstrate replication: only one seed and three epochs were run, and no convergence or aggregate variation was established. No accuracy percentage, confidence interval, or full-reproduction claim is inferred.

## Run 3: checkpoint, data and baseline audit

Reloading the saved checkpoint reproduced **MSE, MAE and loss exactly** on the test split. The independent raw-data comparison passed for all 517 snapshots. Two inexpensive supplemental forecasting baselines were evaluated without changing official scores:

| Baseline | Validation MSE | Validation MAE | Test MSE | Test MAE |
|---|---:|---:|---:|---:|
| Per-node mean of training targets | 0.9535217881 | 0.6425400376 | 1.1001412868 | 0.6420913935 |
| Last input value at each node | 2.8873999119 | 1.1336061954 | 3.0685472488 | 1.0867989063 |

These values support a basic sanity comparison on this one dataset, not superiority over recurrent GNNs or other published models. The last-input baseline operates on the supplied transformed series; its poor performance must not be generalized to raw-count forecasting.

A first-batch gradient diagnostic measured task-loss gradient norm on raw Gamma logits of **3.076149e-5**, versus **0.0025993923** for Adam's weight-decay contribution (about 84.5×). No optimization was performed in this diagnostic. Thus Gamma's increase during the short run cannot be attributed solely to learned task-specific retention. This conclusion concerns the first-batch contributions; their relative sizes were not profiled over the full run. All audit details, grid counts and measurements are in [audit.json](/mnt/shared/Code/AI_Memory_Retention/research/results/audit.json).

## Errors and limitations

Observed setup issues were resolved without upstream changes:

1. Sandboxed Git clone could not resolve GitHub. Retried with approved network access and cloned successfully.
2. The snap `uv` launcher failed due to confinement/user-data permissions. Invoking its installed binary directly succeeded.
3. Host Python 3.14.4 was outside the required version range. uv installed isolated Python 3.11.18.
4. A package-freeze command could not lock the default read-only uv cache. Repeated with a writable task cache successfully.
5. NVIDIA tooling could not communicate with the driver. All experiments used CPU.
6. The web PDF viewer could not open the official PDF; direct download and local extraction/rendering succeeded.

The original failed clone/launcher calls occurred before persistent capture was set up; their observed errors are transcribed in [setup_notes.txt](/mnt/shared/Code/AI_Memory_Retention/research/results/setup_notes.txt). No original failed timing is invented. Runtime tests/training/audit produced no exceptions or nonfinite values. The documented upstream `tests/` directory is absent; the authors' claimed bitwise test suite could not be run.

Unresolved limits: no full ten-seed ChickenPox result; no CLC, link or traffic training; no trained neural-baseline or dissipation-ablation comparison; no GPU memory/timing measurements; no full audit of external dataset preprocessing and potential normalization leakage; no peak memory attribution by model component; no mathematical proof or general stability validation; no edit-aware reuse/invalidation experiment. Network dataset URLs are mutable, so preserve the downloaded artifacts/checksums. Serialized-file hashes validate retained bytes, not guaranteed identical serialization on every platform.

## Outcome classification

- **Successful smoke testing:** actual upstream equations, state flow, task gradients and basic invariances exercised; repeated numerically.
- **Successful partial reproduction:** official ChickenPox loading, training, checkpoint selection and evaluation ran with a disclosed three-epoch/single-seed budget.
- **Full research reproduction:** not completed; no paper-wide or aggregate reproduction claim.
- **Untested assumptions/opportunities:** generalizing dissipation to reasoning systems, selective state reuse, invalidation, and compute savings. These remain proposals in [EXTENSION_OPPORTUNITIES.md](/mnt/shared/Code/AI_Memory_Retention/EXTENSION_OPPORTUNITIES.md).

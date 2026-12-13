# LAMP reproduction guide

## Scope and status

The official implementation is cloned under `/mnt/shared/Code/AI_Memory_Retention/upstream/LAMP`, at **`69f6eb53316ef19296fce4fd25e0a57cb128c231`** (30 October 2026). Source and lockfile remain unchanged. All added scripts, datasets, environment, measurements, and checkpoints live under `/mnt/shared/Code/AI_Memory_Retention/research`.

Completed: an offline synthetic smoke test, its repeatability check, a three-epoch real-data run through the original trainer, checkpoint reload verification, and two supplemental non-neural baselines. **No complete paper table, multi-seed assessment, or long-range ColoredLeafCounting result has been reproduced.** See [the experiment log](/mnt/shared/Code/AI_Memory_Retention/EXPERIMENT_LOG.md).

## Environment and dependency structure

The pinned repository requires Python `>=3.11,<3.12`, and its `uv.lock` targets Linux. The successful environment used CPython 3.11.18, PyTorch 2.2.2+cpu, PyG 2.6.1, torch-scatter 2.1.2+pt22cpu, torch-sparse 0.6.18+pt22cpu, NumPy 1.26.4, scikit-learn 1.9.0, and graphesn 0.2.17. Full versions are in [environment.freeze.txt](/mnt/shared/Code/AI_Memory_Retention/research/results/environment.freeze.txt); the upstream lockfile is the installation authority.

The package roles are:

- **PyTorch:** tensors, automatic differentiation, neural layers, Adam, checkpointing.
- **PyTorch Geometric and scatter/sparse extensions:** graph data, neighbor aggregation, sparse operators. Their compiled wheels must match the selected PyTorch build.
- **torch-geometric-temporal:** forecasting loaders and recurrent GNN baselines. The repository pins a fork at `3a71118d0a33ad4c03cfae5406e31307174e6254`, not an arbitrary latest release. Its dependency metadata is overridden to avoid an old pandas cap incompatible with Python 3.11.
- **graphesn:** reservoir baseline. **scikit-learn:** F1/AUC. **pandas/PyYAML:** results/configurations. **Hugging Face Hub:** CLC/link datasets. **Ray:** parallel GPU runs. **matplotlib:** figures.
- **Optional traffic extra:** torch-spatiotemporal 0.9.5, Lightning 2.5.6, Hydra, OmegaConf; not installed in this investigation.

Even importing `src.models.lamp` executes `src/models/__init__.py`, which imports all baselines. A minimal LAMP-only dependency install can therefore fail on baseline dependencies. The supplied setup uses the full official CPU dependency set, including the development group selected by uv's default sync behavior. CUDA packages and traffic extras were not installed.

## Install and verify the pinned code

Run from the research workspace:

```bash
cd /mnt/shared/Code/AI_Memory_Retention
bash research/setup_cpu.sh
git -C upstream/LAMP rev-parse HEAD
git -C upstream/LAMP status --porcelain
```

The setup script clones and checks out the exact commit if no clone exists. For an existing checkout it refuses a different commit or tracked modifications. It installs using `uv sync --frozen --extra cpu`, with the environment/cache/Python runtime outside the upstream checkout. On this machine the snap launcher failed; the installed binary worked:

```bash
UV_BIN=/snap/astral-uv/current/bin/uv bash research/setup_cpu.sh
```

The first observed install used `/tmp/lamp-uv-cache` and `/tmp/lamp-python`, with `UV_PROJECT_ENVIRONMENT` set to `research/.venv`. That temporary Python location can disappear after system cleanup. The provided setup script instead uses durable `research/.python-runtime` and `research/.uv-cache`; rerun setup if the current environment no longer starts. The durable-path convenience script was syntax-checked; the equivalent frozen CPU sync was the installation actually executed. Internet access is needed for first installation; a cached environment and dataset support offline tests thereafter.

Do not replace Python 3.11 with the host's Python 3.14 or upgrade Torch/NumPy “to fix” an error without treating that as a separately documented environment experiment. Avoid modifying the original lockfile. The upstream docs suggest `pytest tests`, but **this commit contains no tests directory**; our smoke script is an added test, not recovery of the claimed bit-for-bit author validation suite.

## Smallest useful checks

### A. Offline equation and gradient smoke test

```bash
cd /mnt/shared/Code/AI_Memory_Retention
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -v -o research/results/new_smoke.time.txt \
  timeout 60 research/.venv/bin/python research/smoke_test.py \
  --output research/results/new_smoke.json
```

It runs the actual upstream model on three snapshots of a four-node path, two input features, eight hidden channels, two Euler steps, seed 11, CPU, one Torch thread. It checks matrix constraints; normalized graph operators; agreement with an independently assembled dense forward equation; finite forward/backward values; gradients reaching the first input and Gamma; one optimizer update; carry versus reset; permutation equivariance; fixed/zero damping; and link-output shape. No dataset download is required.

This is the smallest useful *implementation* check. Its arbitrary target and one update cannot measure forecasting quality, long-range memory, or selective invalidation. Its JSON loss is diagnostic, not a research benchmark score.

### B. Small real-data pipeline experiment

```bash
cd /mnt/shared/Code/AI_Memory_Retention
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -v -o research/results/new_chickenpox.time.txt \
  timeout 180 research/.venv/bin/python research/train_small.py \
  --epochs 3 --seed 11 --output research/results/new_chickenpox
```

`train_small.py` permits only 1–5 epochs and refuses an existing output directory. A one-epoch run is the smallest meaningful real-data pipeline check; three epochs additionally show repeated optimization. The executed run used all ChickenPox snapshots and the paper-selected model, optimizer, and batch size. Only the epoch budget, single-seed scope, deterministic flag, CPU device, and thread count differ from the full assessment. A timing wrapper calls the original `train_epoch` without changing its updates; the original `fit` selects and reloads the best validation-loss checkpoint and evaluates all splits. No early-stop rules, reset policy, loss functions, splitting, or normalization were rewritten.

The external timeout includes imports, loading, training, and evaluation. It is a wall-clock guard, not a hard RAM cap. The executed process used approximately 386 MiB peak RSS. Do not infer traffic or CLC requirements from this tiny dataset.

### C. Read-only audit and supplemental baselines

```bash
cd /mnt/shared/Code/AI_Memory_Retention
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -v -o research/results/new_audit.time.txt \
  timeout 60 research/.venv/bin/python research/audit_run.py \
  --output research/results/new_audit.json
```

This script audits the retained `chickenpox_3epochs` checkpoint, cached data and `chickenpox.raw.json`. It requires those artifacts and does not launch more training. It evaluates a training-only per-node target mean and last-input persistence, reloads the checkpoint, checks exact tensor correspondence between raw data and cached splits, and measures initial gradients. The supplemental baselines are not inserted into upstream result tables.

## Datasets and preprocessing

| Task | Actual loader and data contract | Splits and important details |
|---|---|---|
| ColoredLeafCounting | `src/datasets/tasks/leaf_counting.py`; Hugging Face `FabrizioDeCastelli/ColoredLeafCounting`; downloads `spider.pt`, selected `data.pt`, `splits.json` | Six settings: T=200,400,600 × K=1,3. Paper: 600 sequences per setting; 51-node spider, five arms of length ten. Fixed provided split indices, described as 80/10/10. Targets standardized using training targets only. |
| ChickenPox | `NodePredictionDataset` + pinned temporal fork's `ChickenpoxDatasetLoader` | 521 raw rows become 517 snapshots after four input lags. 20 nodes, 102 raw edge entries including self loops. Actual 415/51/51 chronological snapshots. No extra normalization by this loader or LAMP. |
| Wikipedia Math | `WikiMathsDatasetLoader` via the same node wrapper | 80/10/10 chronological slicing after the external loader's processing; paper reports 1,068 nodes, 723 snapshots. Not downloaded here. |
| Twitter Tennis | `TwitterTennisDatasetLoader` via the node wrapper | Same split logic; paper reports 1,000 nodes, 120 snapshots and evolving edges. Not downloaded here. |
| AS-733 / Bitcoin-alpha | `src/datasets/tasks/link_prediction.py`; Hugging Face `FabrizioDeCastelli/temporal-link-level-prediction` | Pre-split `.pt` files with fixed negative edges. Do not resample negatives or guess split proportions. Paper reports 7,716 / 3,783 nodes respectively. Not downloaded here. |
| METR-LA / PeMS-Bay | Separate traffic runner and `tsl` loaders | 12-step windows, 12-step horizons, validation 0.1/test 0.2, target StandardScaler through data module, masked losses/metrics. Not run. |

In CLC, leaf blinks carry their assigned color; the root should count blinks matching its own color across the full sequence. For K=3, root color is provided every timestep. For K=1, the loader leaves root input zero and the task reduces to counting all leaf emissions. Only the root's final prediction is scored. The graph is static in this benchmark even though the model supports snapshot-varying edges. CLC is the smallest *published long-range retention task*, but it is not the cheapest environment smoke test. Truncating T while retaining the original count targets would change the task incorrectly; do not do this silently.

### Dataset reproducibility and possible leakage

`LAMP_DATA_ROOT` redirects dataset storage and must be set before importing `config.paths`. The harness sets it to `research/data`. Node caches depend on filenames, not on split settings or a preprocessing version hash: use a new data directory for a different split. CLC/link Hub downloads do not pin dataset revisions in the source; retain exact files and hashes when reproducing. Node loaders can fetch mutable upstream URLs. The supplied [provenance manifest](/mnt/shared/Code/AI_Memory_Retention/research/results/provenance.json) and run JSON record source/data hashes.

For ChickenPox, the JSON served by the external project already contains floating-point values with overall mean 0 and standard deviation 1. The inspected fork uses these directly, although its docstring describes weekly counts. Our cached input/target tensors match those JSON values exactly. **Do not interpret MSE as raw cases-squared or persistence as raw-count persistence.** The original preprocessing script and scope of its normalization were not established here; full-series normalization could create leakage and warrants a separate audit. No preprocessing was changed to address that uncertainty. Validation/test lag windows can include observations immediately before the split boundary; this is observable past context, not automatically target leakage.

## Original experimental methodology

`main.py` expands Cartesian hyperparameter grids and performs model selection using the validation monitor. Within each run, `training.fit` saves the epoch with the strictly smallest validation **loss**. `min_delta` controls a separate patience counter; stopping is when `epoch - patience_epoch > patience`. After restoring the best checkpoint, training/validation/test scores are written. The test split is not used to choose an epoch or grid entry, although test scores are produced for each run.

`run_reinit.py` assesses the selected configuration using consecutive seeds from dataset defaults. **Those seeds differ from the exact seed lists in `paper/*.yaml`.** To target a paper table, use `paper.reproduce` with its explicit table settings and seeds. CLC uses five seeds and up to 250 epochs; node prediction uses ten seeds and up to 1,000 epochs; link settings use five seeds and up to 1,000 epochs, all with patience 50 in the inspected defaults. Summaries use pandas sample standard deviation (ddof=1).

The ChickenPox tuning grid has **2,400 configurations**; WikiMat 2,400; TwitterTennis 1,800; AS-733 576; BitcoinAlpha 1,152. CLC's LAMP grid has 36 configurations per setting, across six settings. These counts were computed, not trained. Therefore the README's quick-start table command and `main.py` are not smoke tests.

The paper reproduction helper skips runs with matching saved configuration/seed/determinism metadata. Its skip key does not hash datasets, code, dependency environment, or dataset defaults. Use a fresh result root for a changed experiment. `fit_or_log` logs exceptions rather than re-raising; a launcher returning is not evidence every run succeeded. Check artifacts and finite metrics.

## Escalating to an actual paper reproduction — not executed

The next useful target is the complete ChickenPox entry, retaining the original splits, ten seeds, model settings and stopping budget:

```bash
# Only after approving the larger run budget; not launched in this investigation.
cd /mnt/shared/Code/AI_Memory_Retention/upstream/LAMP
LAMP_DATA_ROOT=/mnt/shared/Code/AI_Memory_Retention/research/data \
  /mnt/shared/Code/AI_Memory_Retention/research/.venv/bin/python \
  -m paper.reproduce paper/node_prediction.yaml --entries ChickenPox --cpu --deterministic
```

That official command writes generated results beneath the upstream checkout's ignored `experiments/` directory. To keep every generated output separate, launch the same entry point through a small explicit output-path adapter (no evaluation changes):

```bash
cd /mnt/shared/Code/AI_Memory_Retention/upstream/LAMP
LAMP_DATA_ROOT=/mnt/shared/Code/AI_Memory_Retention/research/data \
  /mnt/shared/Code/AI_Memory_Retention/research/.venv/bin/python - <<'PY'
import runpy, sys
from config import paths
paths.EXPERIMENTS_PATH = '/mnt/shared/Code/AI_Memory_Retention/research/full_assessment'
sys.argv = ['paper.reproduce', 'paper/node_prediction.yaml', '--entries', 'ChickenPox', '--cpu', '--deterministic']
runpy.run_module('paper.reproduce', run_name='__main__')
PY
```

These are instructions, not completed experiments. At the observed short-run speed, 10 × 1,000 epochs could take on the order of 1–2 hours before early stopping, with substantial environment-dependent variation. This is a rough extrapolation, not a measured full-run duration or an approved job. Agree on a wall-clock cap first. Then consider CLC T200/K1 and T200/K3 with exact data and five seeds to assess retention.

For GPU reproduction choose exactly one upstream extra (`cu118` or `cu121`) matching driver support and rebuild a separate environment. Synchronize CUDA around timing, report allocated/reserved VRAM as well as process RAM, and retain seeds and device details. No GPU experiment was possible here.

## Verification standard

A smoke test passes when its assertions pass. A pipeline reproduction succeeds when original loading/training/checkpoint/evaluation paths work with recorded deviations. A paper result is reproduced only after completing the corresponding settings and seed protocol and comparing aggregate metrics with uncertainty. The three-epoch MSE happening to be near the published mean does not meet that standard. Inspect [the architecture guide](/mnt/shared/Code/AI_Memory_Retention/ARCHITECTURE_GUIDE.md) for state-reset and dissipation details before interpreting any comparison.

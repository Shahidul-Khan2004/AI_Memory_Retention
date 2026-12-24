# Addition Replay Baseline (`experiments/addition_replay`)

**Project:** Adaptive Computational Memory Retention in Neural Reasoning Systems  
**Milestone:** Deterministic baseline (no learned controller, no LAMP implementation, no grid transfer, no novelty claim, no speedup claim)

## Research question

> After editing one digit of a completed addition problem, which neural computations actually have to run again?

This experiment uses a small PyTorch single-column classifier (`AdditionColumnNet`: `Linear(3, 32) -> ReLU -> Linear(32, 20)`, **788 trainable parameters**) to compare three independent solvers on single-digit edits:

1. **Fresh solve** — calls the neural network on every column of the edited problem using the newly propagated carry.
2. **Edited column only (intentionally unsafe)** — executes the edited column directly with its correct incoming carry from the unchanged columns to its right, keeps all other cached output digits even when the carry changes, and updates `final_carry` only when the most significant column itself was edited.
3. **Exact dependency-aware replay** — checks the full input triple `(digit_a, digit_b, carry_in)` against the immutable cached record **before** invoking the model.

Where neural work is actually skipped: in [`replay.py`](replay.py), inside `solve_exact_replay`, the branch `if cached.inputs == current_inputs:` reuses the immutable cached `ColumnRecord` and never enters `ColumnModelWrapper.predict` (verified independently by a PyTorch `register_forward_pre_hook` spy test in [`tests/test_addition_replay.py`](tests/test_addition_replay.py)).

## Algorithm & column convention

- Operands are fixed-width ASCII decimal strings (`leading zeros preserved`).
- Column `0` is the units (rightmost) column; iteration proceeds right to left.
- Outgoing carry from the most significant column is stored separately as `final_carry`.
- On each column call, `ColumnModelWrapper.predict` passes one `[1, 3]` float32 row to the frozen model in `eval()` mode under `torch.inference_mode()`. Python selects `predicted_total = argmax(logits)`, then computes `digit = predicted_total % 10` and `carry_out = predicted_total // 10`. Python routes `carry_out` to the next column left; exact addition is never substituted for prediction.
- Hidden-unit change counts (`|diff| > 1e-6` out of 32 post-ReLU units) are computed afterwards in a separate audit pass comparing independent original and fresh traces. They never drive reuse decisions.

## Requirements

- Python 3.10+ (tested on **Python 3.14.4**)
- PyTorch 2.0+ (tested on **PyTorch 2.14.1+cu130**, CPU-only wheels also work; GPU optional)
- Standard library for everything else (`requirements.txt` lists only `torch>=2.0`).

If you already have the local repo virtualenv at `sandbox/.venv/bin/python`, use it as shown below (nothing in `experiments/addition_replay` imports from `sandbox/`). On a clean laptop checkout, create any venv and run `pip install -r experiments/addition_replay/requirements.txt`.

## Quick start (one command)

From the repository root, prepare weights if needed, run the terminal walkthrough and 1,000-edit benchmark (with isolated CPU timing), and generate the offline HTML report:

```bash
sandbox/.venv/bin/python -m experiments.addition_replay
```

Offline HTML report output: `experiments/addition_replay/runs/latest/report.html` (ignored by Git; opens directly from disk with no server or network access).

## Separate commands

```bash
# Run all unit and integration tests (uses stdlib unittest)
sandbox/.venv/bin/python -m unittest discover -s experiments/addition_replay/tests -v

# Retrain from scratch (seed 42, Adam lr=0.01, post-update eval, CPU)
sandbox/.venv/bin/python -m experiments.addition_replay train

# Run using an explicit trusted local checkpoint (read-only; preserves original)
sandbox/.venv/bin/python -m experiments.addition_replay run \
  --checkpoint sandbox/02_training/outputs/best_model.pt \
  --output-dir experiments/addition_replay/runs/supplied_checkpoint

# Run benchmark + regenerate artifacts and compact tracked summary
sandbox/.venv/bin/python -m experiments.addition_replay benchmark \
  --output-dir experiments/addition_replay/runs/latest \
  --summary-out experiments/addition_replay/results/summary.json

# Run a custom fixed-width edit (or no-op) and regenerate the HTML report
sandbox/.venv/bin/python -m experiments.addition_replay custom \
  --a 0999 --b 0000 --new-a 0999 --new-b 0001
```

## Worked example: why the same position can cost 1 call or 2 calls

Start from `128 + 244 = 372` (cached original solve, 3 columns). Replace the units digit `8` (column 0):

- **`128 -> 127` (1 of 3 calls):** Units `(8, 4, 0) -> (7, 4, 0)` runs and predicts `11` (digit `1`, carry out `1`). Because the carry stayed `1`, tens still receives `(2, 4, 1)` and hundreds still receives `(1, 2, 0)` — both **REUSE** cached records. Answer: `371` (naive also happens to get `371`).
- **`128 -> 125` (2 of 3 calls):** Units `(8, 4, 0) -> (5, 4, 0)` runs and predicts `9` (digit `9`, carry out `0`). Now the carry **dropped from `1` to `0`**, so tens receives `(2, 4, 0)` instead of `(2, 4, 1)` and **must RUN**, changing `7` to `6` (carry out stays `0`). Hundreds still receives `(1, 2, 0)` and **REUSE**s `3`.
  - **Edited column only (unsafe):** keeps stale tens digit `7` → **`379` (WRONG)**.
  - **Exact replay:** recomputes units and tens → **`369` (EXACT, 2 of 3 calls)**.

## Measured results (1,000 random edits, width 16, seed 42)

Protocol matches `sandbox/03_replay/replay.py` RNG order exactly (edit list SHA-256: `331c465623e8700f4e5ca9b4934e28dce35b2302656db6c80c02c043c234a1c1`). All three methods execute separately (`1 row/call`, frozen weights on CPU, `threads=1`).

| Method | Exact answers | Agree w/ fresh | Errors | Trace exact | Calls / rows | Calls / edit | Skipped vs fresh | Median µs (p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh solve | 1000/1000 | 1000/1000 | 0 | — | 16000 | 16.000 | 0.00% | 729.06 (740.36) |
| Edited column only (unsafe) | 656/1000 | 656/1000 | 344 | — | 1000 | 1.000 | 93.75% | 66.33 (74.34) |
| Exact replay | 1000/1000 | 1000/1000 | 0 | 1000/1000 | 1377 | 1.377 | 91.39% | 70.41 (124.75) |

*Original solve (`16,000` calls across `1,000` problems; one-time cache build median `774.94 µs`, p95 `892.13 µs`) is excluded from per-edit counts and latency. Timing uses `n = 3,000` samples/method (`1,000` edits × `3` repeats, warmup `50`, rotated order, `time.perf_counter_ns`, excluding I/O and audits).*

**Call distribution (exact replay):** `1` call: `656` edits, `2` calls: `312`, `3` calls: `31`, `4` calls: `1` (worst random edit `#284`, `9083090687167758 + 4914995079951774 -> 9089090687167758 + 4914995079951774`, naive `13994085767119532` vs exact `14004085767119532`). Stress cases `16 nines + 0 <-> + 1` require all `16/16` calls.

**Cache footprint (width 16, single problem):** `3,648` B raw float32/int32 payload (`hidden[32] + logits[20] + metadata`); `14,631.5` B mean canonical JSON with vectors (max `15,029` B); `10,336.0` B mean shallow Python containers.

### Differences vs historical Dec 21 CPU run

- Edit-count results match the historical reference (`344` naive errors, `1,377/16,000` calls, `91.39%` skipped, `0` row-by-row mismatches vs `sandbox/03_replay/reference_edits.csv`).
- **Training logging fix:** The old sandbox loop logged loss/accuracy *before* `optimizer.step()` while saving weights *after* it (logged `0.190034` vs `0.189634` on CPU reload of `sandbox/02_training/outputs/best_model.pt`). Our tracked trainer evaluates *after* `optimizer.step()` in `eval()` mode, stopping at epoch `914` with logged loss `0.184493` and reloaded CPU loss `0.184493` (`|diff| = 0.00e+00`). Both checkpoints reach `200/200` with identical always-zero hidden units `[7, 8, 17, 29]`.
- **Fair execution & timing:** The edited-column-only baseline is now executed separately (1 real neural call/edit) rather than simulated from replay, and isolated timing is measured separately.

## Limitations (plain English)

- **Exhaustive local fit, not generalization:** All `200` valid `(a, b, carry_in)` triples appear in training. `200/200` checks exact fit on the entire single-column domain, not generalization to unseen inputs.
- **Hand-coded policy:** Python manages carry routing and the exact triple-match reuse check. There is no learned retention controller here.
- **No speedup claim:** For a 788-parameter MLP with batch size 1, Python loop and tensor-creation overhead compete with matrix multiplies; fewer column calls do not by themselves prove practical speedups on larger or batched workloads.
- **Tiny task baseline:** A 200-entry lookup table could replace this network. This milestone exists to establish exact work counting, cache immutability, and reproducible verification.

## Next experiment

Move from hand-coded exact triple matching to a **recurrent neural solver** that passes a learned hidden vector between steps (and later to a separate grid reasoning task). Check fresh whole-answer accuracy first (including long carry chains), keep exact replay as the baseline, and only then test whether a **learned pre-update decision rule** can decide what to recompute before running expensive updates — including testing transfer across tasks.

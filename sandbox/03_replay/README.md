# Experiment 03 | When does a digit edit stop mattering?

**21 December 2026** · A teaching experiment using the Experiment 02 checkpoint.

## Run it

Extract the archive at the root of AI_Memory_Retention. It adds sandbox/03_replay. It expects the existing sandbox/02_training/model.py and sandbox/02_training/outputs/best_model.pt. The experiment uses the same PyTorch environment and runs on CPU. No training is needed.

```bash
sandbox/.venv/bin/python sandbox/03_replay/replay.py
```

Read the first worked example in the terminal. Compare your results with reference_run.txt and reference_edits.csv. A new run writes outputs/edits.csv inside 03_replay. Read the operands as strings to preserve leading zeros and avoid rounding 16-digit integers in spreadsheet software.

## Follow one edit

Start with 128 + 244 = 372. Replace 8 with 5. Read from right to left.

| Place | Old input | New input | What happens |
|---|---|---|---|
| Units | 8, 4, 0 | 5, 4, 0 | The model predicts 9 instead of 12. Write 9. The carry falls from 1 to 0. |
| Tens | 2, 4, 1 | 2, 4, 0 | The incoming carry changed. The prediction falls from 7 to 6. Both send 0 to the hundreds. |
| Hundreds | 1, 2, 0 | 1, 2, 0 | The model would receive exactly the same input. Keep the saved 3 and skip the call. |

The result is 369. Keeping the old tens digit would give 379.

**Try predicting the second example.** If 8 changes to 7, the units sum becomes 11. Which column will see a different input next? Check the second trace.

## What the code does

1. The same frozen network returns a predicted sum from 0 to 19 and 32 temporary hidden values. Python splits the prediction into the digit and carry. Only the carry crosses to the next column.
2. A cache stores the previous input, prediction and hidden values for each position. In Solver.solve, the input comparison happens before predict. If the three inputs match and the model is unchanged, it reuses that column. The hidden values are kept for inspection. The decision does not need them.
3. In compare, replay finishes before the fresh check. The script checks the answer against Python arithmetic and compares every cached input, prediction and hidden vector with fresh execution. The edited-column-only control simulates keeping all other saved columns.
4. The code checks single-digit combinations, examples, a full 16-column carry chain and its reversal. It then samples 1,000 pairs of 16-digit strings with leading zeros allowed, using seed 42. It uniformly selects an operand, a position and one of nine replacement digits. Every edit changes the true sum. Stress checks are separate from the random sample.

## What we measured

The trained checkpoint scored 200/200 over its complete single-column training domain. For the units example, the 11 unchanged values were all zero. Four hidden units (7, 8, 17, 29) were zero for all 200 inputs. The other seven can activate elsewhere. Counting zeros after running both inputs does not demonstrate avoided work.

| Calls per edit in exact replay | Number of edits |
|---|---:|
| 1 | 656 |
| 2 | 312 |
| 3 | 31 |
| 4 | 1 |

Exact replay matched every fresh trace and all 1,000 answers. Updating only the edited column gave 344 errors. Exact replay used 1,377 network calls compared with 16,000 for fresh evaluation. A complete carry chain needed all 16 calls.

The 91.39% reduction counts calls after the original solve. The loop still checks 16 positions. No elapsed-time advantage was measured. The experiment uses a hand-coded carry rule. It demonstrates neither learned reuse nor cross-task transfer. The network saw all possible local inputs during training.

**Why move to a recurrent model next?** A changed incoming carry with fixed digits always changes that column's output digit. Under a choice of keeping the entire old column or running it again, skipping such a call causes an error. There is no room for an extra exact skip under those rules. A 200-entry lookup table could also replace these network calls entirely. This experiment is a baseline for learning how to count work.

The next experiment should train a model that passes a learned vector between steps. First check fresh whole-answer accuracy, including long carry chains. Then test whether a changed vector can sometimes be safely reused. Keep exact replay as the comparison before training a controller.

## Optional correction for future training

The original loop logs scores from before optimizer.step() but saves weights from after it. The uploaded final CSV loss is 0.190034. Evaluating the uploaded weights on CPU gives 0.189634 with all 200 predictions correct. No retraining is needed for this experiment.

To align metrics with saved weights on future runs, apply the included patch once from the project root. This changes train.py only. Training again would replace existing outputs, so keep a copy of the current checkpoint and history if you plan to retrain.

```bash
git apply --check sandbox/03_replay/metrics.patch && git apply sandbox/03_replay/metrics.patch
```

The patch runs a second forward pass after each update with gradients disabled. Timing will include that pass. In a separate CPU training run, the selected checkpoint's measured loss matched the corrected history. Epoch counts may vary across devices.

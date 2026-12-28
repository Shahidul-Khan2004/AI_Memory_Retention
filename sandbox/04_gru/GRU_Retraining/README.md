# Retraining the 16-column GRU for exact sums

Research log for 28 December 2026. All scores below count a whole sum only if all 16 output digits and the overflow bit match integer addition. These runs used Python 3.12.16, PyTorch 2.16.0+cpu and two CPU threads. The 2,000 natural and 500 stress test examples remain unscored. Their identities are used to prevent overlap. Only the training set supplies gradient updates.

**Recommended pilot checkpoint — gru_long_carry.pt.** Script 21 retrained the digit head of the original frozen solver using training examples and a common margin objective. It passed the diagnostic suite. It is a two-stage trained solver. Script 10 is the separate end-to-end training run requested from scratch. Its final checkpoint still made rare errors.

Start with `python 08_exact_replay.py gru_long_carry.pt --device cpu` from this folder. See HOW_TO_RUN.md for every experiment. Run `python 22_followup.py` for the final extra sample.

| Solver | Natural dev / 1,000 | Stress dev / 500 | Random A / 50,000 | Carry cases / 6,800 | Both end in 0 / 5,000 | Random B / 50,000 |
|---|---:|---:|---:|---:|---:|---:|
| Original epoch 22 | 990 | 493 | 49,513 | 6,746 | 0 | — |
| Earlier +0.6 adjustment | 1,000 | 500 | 50,000 | 6,800 | 5,000 | 49,997 |
| Fresh epoch 31 | 1,000 | 500 | 49,981 | 6,799 | 4,993 | — |
| Fresh epoch 61 | 1,000 | 500 | 49,994 | 6,800 | 4,996 | — |
| Extra units loss | 1,000 | 500 | 49,996 | 6,800 | 4,999 | — |
| Fresh plus diverse data | 1,000 | 500 | 49,992 | 6,799 | 5,000 | 49,996 |
| New digit head | 1,000 | 500 | 50,000 | 6,799 | 5,000 | 49,999 |
| Original head, hinge | 1,000 | 500 | 50,000 | 6,799 | 5,000 | 49,997 |
| Pooled margin | 1,000 | 500 | 50,000 | 6,799 | 5,000 | 50,000 |
| Pooled margin with extra long carries | 1,000 | 500 | 50,000 | 6,800 | 5,000 | 50,000 |

A dash denotes a comparison that was not run. Script 11 generates random A, and script 15 generates random B and 20,000 two-column cases. The final candidate also passed all 20,000, all sums of two operands in 0–99, 100 repeated-digit pairs and 16 all-nines chains. In full solves it got both sides right for 4,096 carry toggles and 16,384 single-digit edits. Seven deterministic replay examples agreed with the full solver and ground truth. No learned controller ran. No test of wall-clock savings was performed.

The last check after selecting this candidate used a different seed, 7920491. The model passed 16,384 uniform and 8,192 long-carry cases. Script 22 excludes the original data splits and duplicate pairs within that sample. It does not explicitly exclude every augmented pair or earlier probe. Treat all results as diagnostics. Some structured groups overlap. A finite suite cannot establish correctness for all 10^32 ordered pairs.

The final natural and stress losses were 0.010010 and 0.010251, respectively. The margin fit optimized the separation of competing digit scores and the distance from the previous weights. It does not minimize cross-entropy. Report these losses alongside exact match. When using confidence features later, recompute the margins and separately assess whether they track errors.

## What changed

The model still has 8,652 trainable parameters. It reads two one-hot digits and a 32-value message from the next less significant column at the preceding round. The same GRUCell updates its own 32-value state at every position for 16 synchronous rounds. A decimal head predicts the output digit. A two-class head supervises every outgoing carry during training and produces the final overflow. No explicit carry enters the cell during inference. No trained checkpoint here contains an after-training bias override or an arithmetic fallback.

The previous run qualified for early stopping at epoch 22. Its targets were 98% natural and 95% stress accuracy for three consecutive epochs. In the original checkpoint, units 0 + 0 became 1 at round 2. The units position has no incoming neighbor, so this local mistake affects every input ending in that pair. It was present even in 97 training examples. The ordinary training objective averages digit errors across columns. A single recurring failure in 97 out of 160,000 final training digit positions contributes only about 0.061% of the positions, even though it spoils 0.97% of the training sums. The auxiliary terms add further supervision. Rarity is a plausible contributor. The experiment does not isolate the unique cause.

1. **Fresh training.** The new stopping threshold requires three consecutive 100% scores on both development sets. We kept the data, seed, architecture, Adam, loss and round curriculum. The trainer also supports an optional CUDA device. The fresh CPU trajectory differed from the laptop's even with seed 42. In this trajectory the original stopping rule would have ended at epoch 18. Both sets first hit 100% at epoch 30, then stress accuracy fell to 88.8% at epoch 32. Epochs 59–61 passed consecutively. The selected epoch 61 used the scheduled learning rate of 0.00075.
2. **Supplementary controls.** A separate run starting at the original epoch 22 with fresh Adam at 0.0005 reached perfect development performance once in eight extra epochs. In a matched three-epoch comparison at 0.00025 the usual loss stayed at 990/1,000 and 493/500. Adding 0.25 times the final units cross-entropy to that loss produced 1,000/1,000 and 500/500 in all three epochs. This variant still missed other positions. It is an isolated comparison with the original weights and a reset optimizer. It did not feed into the fresh run.
3. **Additional training data.** The epoch-61 checkpoint solved all 100 units combinations. Four misses with both inputs ending in zero were now hundreds-column errors. For example, 1005662271875490 + 2987818456449500 should give 3993480728324990. It gave 3993480728324890. We continued from epoch 61 with fresh Adam for a fixed eight epochs, generating 8,192 distinct training pairs each epoch, half uniform and half enriched with 0+0, 9+9, and pairs summing to 9 or 10 in different positions. Learning rates were 0.0003 for five epochs and 0.0001 for three. All weights were trainable. The loss and inference code stayed the same. This changed several factors together, so an improvement cannot be attributed to just the data distribution.

## Reading the results

### What a better digit classifier can and cannot fix

Every classifier variant below starts from the same original epoch-22 GRU and preserves the original overflow head. The new training touches the 330 digit classifier weights and biases. The other 8,322 parameters are frozen. A better final prediction can arise entirely from decoding the same hidden vectors differently. This matters for our future controller, since cached margins and predicted labels still need to be regenerated.

- Script 16 discards the original digit head and learns a fresh linear classifier on 160,000 final training vectors. L-BFGS fits cross-entropy with a small weight penalty. Training targets come from integer arithmetic in the training split. Intermediate predictions can degrade because only the final round is used.
- Script 17 keeps the original classifier and uses the margin, the correct digit's score minus its strongest rival. The objective encourages a margin of one for all positions. The SGD run oscillated and ended at the 100-step limit with 98 training digits below that margin despite all winners being correct.
- Script 18 fits the same kind of separation with a squared penalty for shortfalls and a small penalty on the change from the original classifier. It uses L-BFGS on progressively expanded sets of training positions below margin. The 75,536 sums combine the original training data and the generated pairs from script 14. The final minimum training digit margin was about 0.928. The penalty is soft.
- Script 21 repeats that fit with 2,048 extra generated examples for every forced carry length from 8 to 16, bringing the total to 93,968 training sums. There is no rule at inference for zero, carry length or any particular input. The new cases exclude the earlier diagnostic pairs and the original splits. These checks influenced the research design, so they are development evidence.

### A counterexample worth studying

On 425430289696273 + 1574569710303728 the sum should be 2000000000000001. The most significant digit should stay 1 for 15 rounds and become 2 in round 16. The original GRU's outgoing carry prediction one column earlier switches at round 15. Its old digit head correctly picks 2 at the final round, with scores 9.027 for 1 and 9.171 for 2. The pooled margin head in script 18 reverses that decision, with 10.595 for 1 and 9.629 for 2. It predicts 1000000000000001 even after passing both 50,000-sum random sets. The internal GRU is identical between these two cases. A correct auxiliary carry prediction alone cannot force a correct digit because cells receive the full hidden vector. See results/caldiag.log.

### What the earlier bias adjustment did

Adding 0.6 to the zero logit in every position changed the softmax denominator, leaving the nine other logits untouched. In the natural development set the mean loss on true zero digits fell from 0.01145 to 0.00706. The mean on nonzero digits rose from 0.00943 to 0.01037. The resulting final natural loss including overflow rose from 0.00964 to 0.01005. On the stress set it fell from 0.00606 to 0.00594. Higher accuracy can coexist with either change. This adjustment was selected after inspecting development errors and is retained as a diagnostic comparison. See results/bias.log and results/caldiag.log.

### Evidence and next step

The data in results/old.json, interim.json, new.json, boundary.json, diverse.json, head.json, margin.json, pool.json and long.json correspond to the variants above. The extra diagnostic logs use prefixes d, h, m, p and l for scripts 14, 16, 17, 18 and 21. The adjusted comparison is in bias.log, caldiag.log and calextra.log. The fresh run history is history.csv. The later training histories are separate. The final follow-up is in followup.log.

Read [Kaiser and Sutskever, Table 1](https://arxiv.org/pdf/1511.08228) for the exact-output criterion and [Price, Zaremba and Sutskever, section 5 and Figure 6](https://arxiv.org/pdf/1611.00736) for failures on long carries. The [reference implementation](https://github.com/openai/neural-gpu) documents the addition stress experiment. These are related convolutional recurrent models. We did not reproduce their training. The workbook was left unchanged. See Gemini_Literature_Update.md for the requested handoff.

Before training a controller, record the chosen solver hash and feature definitions. Run the frozen checkpoint on the intended GPU and rebuild every cache. Keep the primary test split untouched until the solver, controller and threshold are fixed. Report full-solver accuracy, agreement with that solver, and arithmetic correctness independently. Repeating an incorrect answer is perfect agreement for that case. A universal arithmetic guarantee would require additional verification or a finite, exhaustively validated transition model. That would be a separate architecture experiment.

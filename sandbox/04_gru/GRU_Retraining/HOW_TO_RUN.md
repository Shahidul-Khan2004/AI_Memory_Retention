# Reproduce the solver comparisons

Extract the entire folder and run from inside it with Python and PyTorch installed in the active environment. The CPU reference used Python 3.12.16 and PyTorch 2.16.0+cpu. Reproduction across hardware can yield different training trajectories even with the same seed. The provided checkpoints let you audit results independently of retraining. Use a trusted checkpoint and keep the original files separate from your Git work.

## Run the frozen classifier experiment

```bash
python 16_train_digit_head.py original_epoch22.pt local_head
python 06_audit_gru.py local_head/gru_new_head.pt
python 11_challenge_gru.py local_head/gru_new_head.pt --json local_head/report.json
python 12_paired_carries.py local_head/gru_new_head.pt
python 15_independent_check.py local_head/gru_new_head.pt
python 08_exact_replay.py local_head/gru_new_head.pt --device cpu
```

To check the included model directly, substitute gru_new_head.pt for local_head/gru_new_head.pt and omit --json and the training command. The saved epoch 22 refers to the GRU backbone. The new classifier has its own training history. The digit head is trained on final hidden vectors only. Outputs at intermediate rounds can change. Rebuild output caches, margins, any controller features and labels after changing the classifier.

## Train every weight from scratch

```bash
python 10_train_gru.py
python 11_challenge_gru.py gru_retrained.pt
python 12_paired_carries.py gru_retrained.pt
python 08_exact_replay.py gru_retrained.pt --device cpu
```

The last three commands inspect the supplied epoch-61 checkpoint. To inspect a new run, replace gru_retrained.pt with the printed path under runs. The fresh trainer stores the best epoch even if the three-epoch stopping criterion is never reached. Check the ending streak and individual metrics in summary.txt.

## Reproduce the alternative runs

```bash
python compare_bias.py original_epoch22.pt
python 10b_continue_gru.py original_epoch22.pt local_continue
python 13_boundary_training.py original_epoch22.pt local_boundary
python 13b_control.py original_epoch22.pt local_control
python 14_diverse_training.py gru_retrained.pt local_diverse
python 15_independent_check.py local_diverse/diverse.pt
```

Use new output directories on subsequent attempts. All scripts operate locally. The bias comparison changes a temporary logits tensor in memory only. The control scripts save weights only on meeting their stopping criteria. The CPU audit uses the original trainer, so keep 05_train_gru.py beside it. Other scripts use 10_train_gru.py and the additional probe modules in the same directory. For GPU evaluation on your RTX 4060, use the following commands in an environment with CUDA-enabled PyTorch.

```bash
python 11_challenge_gru.py gru_new_head.pt --device cuda
python 08_exact_replay.py gru_new_head.pt --device cuda
```

GPU execution was not checked here. The replay script compares sparse and dense batches to an absolute tolerance of 0.00001. Keep the error report if that check fails. A difference in the decoded answer must be recorded separately from differences in the hidden vectors.

## Compare two supervised margin objectives

Start from the original weights for both runs. The second fit also uses the generated training pairs from experiment 14. Its feature extractor runs on CPU.

```bash
python 17_margin.py original_epoch22.pt local_margin
python 18_margin_pool.py original_epoch22.pt local_pool
python 11_challenge_gru.py local_pool/gru_margin_pool.pt
python 15_independent_check.py local_pool/gru_margin_pool.pt
python 12_paired_carries.py local_pool/gru_margin_pool.pt
python 08_exact_replay.py local_pool/gru_margin_pool.pt --device cpu
```

All classifier experiments keep the original state dictionary layout. In the metadata, 'epoch' always identifies the original GRU backbone training epoch for these variants. Read the extra 'digit_head_training' field for the classifier history.

## Reproduce the long-carry training variant and the bias comparison

```bash
python 21_long_carry.py original_epoch22.pt local_long
python 11_challenge_gru.py local_long/gru_long_carry.pt
python 12_paired_carries.py local_long/gru_long_carry.pt
python 15_independent_check.py local_long/gru_long_carry.pt
python 19_fresh_edits.py local_long/gru_long_carry.pt
python 06_audit_gru.py local_long/gru_long_carry.pt
python 08_exact_replay.py local_long/gru_long_carry.pt --device cpu
python 20_compare_readouts.py .
python compare_extra.py original_epoch22.pt
```

Script 20 inspects the reference checkpoints at the folder root and prints the late-carry example. The last script runs two probes on a temporary copy with an offset. It discards that copy immediately afterwards.

"""Read-only Experiment 04B audit. Place next to 05_train_gru.py.
Run with: python 06_audit_gru.py path/to/best_model.pt
Requires PyTorch and the original training script. Never fits weights or scores test data.
"""
import argparse
import json
from pathlib import Path
import runpy

import torch


@torch.inference_mode()
def audit():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    path = parser.parse_args().checkpoint
    # Import the original model, labels and split generator without calling main().
    train = runpy.run_path(str(Path(__file__).with_name("05_train_gru.py")))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    for key in ("width", "hidden", "data_seed"):
        if cfg[key] != train[key.upper()]:
            raise ValueError(f"Script and checkpoint differ on {key}. Use the original trainer.")
    torch.set_num_threads(2)
    model = train["ColumnSolver"]().eval()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    print(f"Frozen checkpoint from epoch {saved['epoch']} | CPU | PyTorch {torch.__version__}")
    split_path = path.with_name("splits.json")
    if split_path.exists():
        splits = json.loads(split_path.read_text(encoding="utf-8"))
        print("Using", split_path)
    else:
        splits = train["make_splits"]()
        print("Regenerated splits from the original data seed", cfg["data_seed"])
    count = sum(a % 10 == b % 10 == 0 for a, b in splits["train"])
    print(f"Training pairs with both units digits zero: {count}")

    # In a trace, the axes are example, round, column and class.
    for name in ("natural_dev", "stress_dev"):
        pairs = splits[name]
        x, digits, carries = train["make_batch"](pairs)
        logits, carry_logits = model(x, all_rounds=True)
        pred = logits.argmax(-1)
        bits = carry_logits.argmax(-1)
        # Compare each round against the final integer answer, even at early rounds.
        correct_digits = pred == digits[:, -1:, :]
        correct_overflow = bits[:, :, -1] == carries[:, -1:, -1]
        whole = correct_digits.all(-1) & correct_overflow
        hits = int(whole[:, -1].sum())
        print(f"\n{name} | whole {hits}/{len(pairs)}")
        if hits != saved[name]["correct"] or len(pairs) != saved[name]["count"]:
            raise RuntimeError("Whole-answer counts differ from the saved run. Check splits and environment.")
        print("Whole answers correct by round:", whole.sum(0).tolist())
        print("Digit errors by column, units first:", (~correct_digits[:, -1]).sum(0).tolist())
        print("Final carry errors across all columns:", int((bits[:, -1] != carries[:, -1]).sum()))
        both_zero = (x[:, 0, 0] == 1) & (x[:, 0, 10] == 1)
        missed = ~whole[:, -1]
        print(f"Misses when both end in 0: {int((missed & both_zero).sum())}/{int(both_zero.sum())}")
        if missed.any():
            i = int(missed.nonzero()[0, 0])
            a, b = pairs[i]
            result = int(bits[i, -1, -1]) * 10**cfg["width"]
            result += sum(v * 10**j for j, v in enumerate(pred[i, -1].tolist()))
            print(f"First miss: {a} + {b} -> {result}, expected {a+b}")
            print("Units digit by round:", pred[i, :, 0].tolist())
        # Change only which units digit is read. Every GRU update still runs.
        early = correct_digits[:, 0, 0] & correct_digits[:, -1, 1:].all(-1) & correct_overflow[:, -1]
        print(f"Read units after round 1 and everything else at the end: {int(early.sum())}/{len(pairs)}")

    # Units never receive a message from a higher column. Enumerate the 100 local inputs.
    pairs = [(i, j) for i in range(10) for j in range(10)]
    x, digits, _ = train["make_batch"](pairs)
    logits, _ = model(x, all_rounds=True)
    units = logits[:, :, 0].argmax(-1)
    correct = units == digits[:, -1:, 0]
    print("\nCorrect units predictions out of 100 by round:", correct.sum(0).tolist())
    print("Final units misses (a, b, prediction):",
          [(a, b, int(units[i, -1])) for i, (a, b) in enumerate(pairs) if not correct[i, -1]])
    print("Units for 0 + 0 by round:", units[0].tolist())
    for r in (0, 1, cfg["width"] - 1):
        zero, one = logits[0, r, 0, :2].tolist()
        print(f"Round {r+1:2} | logit for 0 = {zero:.4f} | logit for 1 = {one:.4f}")
    print("No updates to weights or files. No held-out test evaluation.")


if __name__ == "__main__":
    audit()

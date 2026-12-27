"""Experiment 03. Reuse whole decimal columns after one digit changes.

Run from the project root with sandbox/.venv/bin/python sandbox/03_replay/replay.py
The trained network predicts one sum. Python routes the carry to the left.
"""
from __future__ import annotations

import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "02_training"
sys.path.insert(0, str(TRAINING))
from model import AdditionColumnNet

CHECKPOINT = TRAINING / "outputs" / "best_model.pt"
SEED = 42
WIDTH = 16
TRIALS = 1000


@dataclass(frozen=True)
class Column:
    inputs: tuple[int, int, int]
    prediction: int
    hidden: torch.Tensor

    @property
    def digit(self):
        return self.prediction % 10

    @property
    def carry(self):
        return self.prediction // 10


class Solver:
    def __init__(self):
        self.net = AdditionColumnNet()
        self.net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        self.net.eval()
        self.calls = 0

    def predict(self, inputs):
        # Exactly one row per call. A cache hit never enters this method.
        x = torch.tensor([inputs], dtype=torch.float32)
        self.calls += 1
        logits, hidden = self.net(x)
        return Column(inputs, int(logits.argmax(1).item()), hidden[0].clone())

    def solve(self, a, b, cache=None):
        """Visit columns right to left. Check the input tuple BEFORE calling the net."""
        if not (len(a) == len(b) > 0 and a.isdecimal() and b.isdecimal()):
            raise ValueError("Use two nonempty decimal strings of equal width.")
        if cache is not None and len(cache) != len(a):
            raise ValueError("Cache and operands must have equal widths.")
        start = self.calls
        carry = 0
        trace = []
        for i, (da, db) in enumerate(zip(reversed(a), reversed(b))):
            inputs = (int(da), int(db), carry)
            if cache is not None and cache[i].inputs == inputs:
                column = cache[i]            # Keep the old result and hidden values.
            else:
                column = self.predict(inputs)
            trace.append(column)
            carry = column.carry            # Only this bit reaches the next column.
        return trace, self.calls - start


def answer(trace):
    # The extra leftmost digit is the last carry. int() drops any leading zeros.
    return int(str(trace[-1].carry) + "".join(str(c.digit) for c in reversed(trace)))


def compare(solver, a, b, new_a, new_b, show=False):
    """Run replay first. Fresh computation and arithmetic are for verification only."""
    if len(a) != len(new_a) or len(b) != len(new_b):
        raise ValueError("Do not change the operand widths.")
    changed = [i for i, (old, new) in enumerate(zip(zip(a, b), zip(new_a, new_b))) if old != new]
    if len(changed) != 1 or (a != new_a and b != new_b):
        raise ValueError("Replace exactly one digit of one operand.")
    edit = len(a) - 1 - changed[0]  # Column 0 is the units column.
    old, _ = solver.solve(a, b)
    replay, calls = solver.solve(new_a, new_b, old)

    # Diagnostic control. Reuse every other old digit even if the carry changed.
    # This simulates the wrong policy using the mandatory first update above.
    only_edit = old.copy()
    only_edit[edit] = replay[edit]

    fresh, full_calls = solver.solve(new_a, new_b)
    expected = int(new_a) + int(new_b)
    if answer(old) != int(a) + int(b) or answer(fresh) != expected or answer(replay) != expected:
        raise AssertionError(f"Incorrect whole answer for {a}+{b} -> {new_a}+{new_b}")
    for got, ref in zip(replay, fresh):
        if (got.inputs != ref.inputs or got.prediction != ref.prediction
                or not torch.equal(got.hidden, ref.hidden)):
            raise AssertionError("Replay differs from the fresh trace.")
    if calls != sum(c is not prev for c, prev in zip(replay, old)):
        raise AssertionError("Call count disagrees with the trace.")
    if show:
        print(f"\n{a} + {b} = {answer(old)}  ->  {new_a} + {new_b} = {expected}")
        print("Column  Old input    New input    Old sum  New sum  Decision   Hidden values changed")
        for i, (prev, c) in enumerate(zip(old, replay)):
            action = "reuse" if c is prev else "recompute"
            diff = int(((c.hidden - prev.hidden).abs() > 1e-6).sum().item())
            print(f"{i:>6}  {str(prev.inputs):<11}  {str(c.inputs):<11}  "
                  f"{prev.prediction:>7}  {c.prediction:>7}  {action:<10} {diff}/32")
        print(f"Edited column alone gives {answer(only_edit)}. Exact replay gives {answer(replay)}.")
        print(f"Replay ran {calls} of {full_calls} column calls.")
    return dict(a=a, b=b, new_a=new_a, new_b=new_b, edit_from_right=edit,
                expected=expected, edit_only=answer(only_edit), replay=answer(replay),
                fresh=answer(fresh), replay_calls=calls, fresh_calls=full_calls)


def random_edits():
    rng = random.Random(SEED)
    for _ in range(TRIALS):
        a, b = [str(rng.randrange(10**WIDTH)).zfill(WIDTH) for _ in range(2)]
        which = rng.randrange(2)
        pos = rng.randrange(WIDTH)
        operands = [a, b]
        s = operands[which]
        digit = str((int(s[pos]) + rng.randrange(1, 10)) % 10)
        operands[which] = s[:pos] + digit + s[pos+1:]
        yield a, b, *operands


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    solver = Solver()
    inputs = [(a,b,c) for a in range(10) for b in range(10) for c in range(2)]
    states = [solver.predict(x) for x in inputs]
    correct = sum(col.prediction == sum(col.inputs) for col in states)
    print(f"Single-column check on CPU: {correct}/200")
    if correct != 200:
        raise RuntimeError("Check your Experiment 02 checkpoint before running replay.")
    inactive = (torch.stack([col.hidden for col in states]) == 0).all(dim=0)
    print("Zero for all 200 inputs (zero-based indices):", inactive.nonzero().flatten().tolist())

    # The first edit changes a carry, the second preserves it, the third cascades.
    examples = [("128", "244", "125", "244", 2),
                ("128", "244", "127", "244", 1),
                ("0999", "0000", "0999", "0001", 4)]
    for a, b, new_a, new_b, expected_calls in examples:
        row = compare(solver, a, b, new_a, new_b, show=True)
        if row["replay_calls"] != expected_calls:
            raise AssertionError("Unexpected propagation length.")
    for old, b, new in [("9999999999999998", "0000000000000001", "9999999999999999"),
                        ("9999999999999999", "0000000000000001", "9999999999999998")]:
        if compare(solver, old, b, new, b)["replay_calls"] != WIDTH:
            raise AssertionError("Failed the full carry cascade.")
    print("\nFull-width overflow and reverse edit passed (16/16 calls each).")

    rows = [compare(solver, *edit) for edit in random_edits()]
    total = sum(r["fresh_calls"] for r in rows)
    ran = sum(r["replay_calls"] for r in rows)
    failures = sum(r["edit_only"] != r["expected"] for r in rows)
    print(f"\n{TRIALS} random one-digit edits, width {WIDTH}, seed {SEED}")
    print(f"Edited column only (simulated): {failures} wrong answers")
    print(f"Exact replay: {len(rows)}/{len(rows)} whole answers and traces verified")
    print(f"Executed {ran}/{total} calls ({ran/len(rows):.3f} per edit). "
          f"Skipped {100*(1-ran/total):.2f}% relative to fresh execution.")
    print("Counts exclude the original solve. No timing or learned policy was tested.")
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)
    with (out / "edits.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved outputs/edits.csv in the experiment folder.")


if __name__ == "__main__":
    main()

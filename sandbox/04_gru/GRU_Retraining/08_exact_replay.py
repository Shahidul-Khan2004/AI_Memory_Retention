"""Experiment 05B. Place beside 05_train_gru.py. Pass a 16-column checkpoint.
Single-digit edits or no-op, frozen model, one problem per forward pass.
CUDA by default. Use --device cpu for an explicit CPU control.
"""
import argparse
from pathlib import Path
import runpy

import torch
import torch.nn.functional as F

WIDTH = 16
ATOL = 1e-5  # For validation ONLY. A different GRU batch size may change rounding.
CASES = [
    ((128, 244), (127, 244)),                   # same carry
    ((128, 244), (125, 244)),                   # changed carry
    ((999, 0), (999, 1)),                       # carry chain, second operand
    ((10**16 - 1, 0), (10**16 - 1, 1)),         # full-width overflow
    ((128, 244), (128 + 10**15, 244)),          # highest column
    ((128, 244), (128, 244)),                   # no-op
    ((11, 20), (10, 20)),                       # known solver error on epoch 22
]


def encode(pair, device):
    """Units first. No addition labels, carries or fresh outputs enter replay."""
    if len(pair) != 2 or any(not (0 <= v < 10**WIDTH) for v in pair):
        raise ValueError("Expected two unsigned operands of up to 16 digits.")
    digits = [[v // 10**j % 10 for v in pair] for j in range(WIDTH)]
    return F.one_hot(torch.tensor(digits, device=device), 10).flatten(1).float()


def full_trace(model, x):
    """Run the original unmodified solver and capture [round, column, channel]."""
    states = []
    def record(cell, inputs, output):
        states.append(output.clone())

    hook = model.cell.register_forward_hook(record)
    try:
        digits, overflow = model(x.unsqueeze(0), rounds=WIDTH)
    finally:
        hook.remove()
    return torch.stack(states), digits[0], overflow[0]


def replay(model, old_x, new_x, cache):
    # Detect the edit using only the original and edited digit features.
    changed = (old_x != new_x).any(dim=1).nonzero().flatten().tolist()
    if len(changed) > 1:
        raise ValueError("This exercise supports a change in at most one column.")
    # Copy each original state at the SAME round. Preserve cache for future edits.
    result = cache.clone()
    if changed:
        start = changed[0]
        previous = torch.zeros_like(cache[0])
        for t in range(WIDTH):  # zero-based round t corresponds to printed round t+1
            stop = min(WIDTH, start + t + 1)
            # Only previous-round messages can cross to the next column.
            messages = F.pad(previous[:-1], (0, 0, 1, 0))
            local = torch.cat((new_x[start:stop], messages[start:stop]), dim=1)
            # Only these rows are sent to the recurrent cell.
            result[t, start:stop] = model.cell(local, previous[start:stop])
            previous = result[t]
    # Decode the whole final state, including the overflow from its last column.
    final = result[-1:].contiguous()
    return result, model.digit_head(final)[0], model.overflow_head(final[:, -1])[0]


def measured(model, function, *args):
    """Count actual input rows at the GRU boundary, independent of the replay rule."""
    rows = []
    def count(cell, inputs):
        rows.append(inputs[0].size(0))

    hook = model.cell.register_forward_pre_hook(count)
    try:
        output = function(model, *args)
    finally:
        hook.remove()
    return output, rows


def answer(outputs):
    _, logits, overflow = outputs
    digits = logits.argmax(-1).tolist()
    return int(overflow.argmax()) * 10**WIDTH + sum(v * 10**j for j, v in enumerate(digits))


def check(model, old, new, device, verbose=False):
    before, after = encode(old, device), encode(new, device)
    cache, _, _ = full_trace(model, before)
    # The audit solve is deliberately run AFTER replay.
    got, rows = measured(model, replay, before, after, cache)
    expected, dense = measured(model, full_trace, after)
    if dense != [WIDTH] * WIDTH:
        raise RuntimeError("Unexpected fresh execution schedule.")
    # Independent check of possible dependencies using the input digits in Python.
    edits = [i for i in range(WIDTH) if any(
        a // 10**i % 10 != b // 10**i % 10 for a, b in zip(old, new))]
    schedule = [min(t, WIDTH - edits[0]) for t in range(1, WIDTH+1)] if edits else []
    if rows != schedule:
        raise RuntimeError(f"Unexpected GRU work: {rows} vs {schedule}")
    actual, reference = answer(got), answer(expected)
    max_err = (got[0] - expected[0]).abs().max().item()
    if verbose:
        print("GRU rows per call during replay:", rows)
    print(f"{old} -> {new} | cells {sum(rows)}/{sum(dense)} | GRU calls {len(rows)}/{len(dense)} "
          f"| skipped {1-sum(rows)/sum(dense):.2%} | fresh {reference} | replay {actual} "
          f"| truth {sum(new)} | max hidden diff {max_err:.2e}")
    if actual != reference:
        raise RuntimeError("Replay disagrees with fresh execution.")
    for name, a, b in zip(("hidden trace", "digit logits", "overflow logits"), got, expected):
        if a.device != device or b.device != device:
            raise RuntimeError("Unexpected device.")
        torch.testing.assert_close(a, b, rtol=0, atol=ATOL, msg=lambda msg: name + " " + msg)
    return actual == sum(new)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Stopped without falling back to CPU.")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    source = runpy.run_path(str(Path(__file__).with_name("05_train_gru.py")))
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if saved["config"]["width"] != WIDTH or source["WIDTH"] != WIDTH:
        parser.error("Use the original width-16 trainer and checkpoint.")
    model = source["ColumnSolver"]()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.to(device).eval()
    print(f"Experiment 05B | epoch {saved['epoch']} | PyTorch {torch.__version__} | {device}")
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device))
    correct = sum(check(model, a, b, device, i == 0) for i, (a, b) in enumerate(CASES))
    print(f"PASS | fresh agreement {len(CASES)}/{len(CASES)} | arithmetic {correct}/{len(CASES)} "
          f"| hidden histories and final logits checked within atol={ATOL:g}, rtol=0")
    print("GRU counts per edit exclude cache build and verification. No timing or learned policy.")


if __name__ == "__main__":
    main()

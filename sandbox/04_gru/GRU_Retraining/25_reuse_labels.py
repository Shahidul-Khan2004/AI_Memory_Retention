"""Experiment 25A. What happens if we reuse just one cached GRU state?

Run beside the frozen checkpoint:
    python 25_reuse_labels.py gru_long_carry.pt --device cuda

Teaching probes only. Each edit changes the units column. Rounds 1..16,
columns 0..15 (units first). The solver never receives ground truth.
No controller is trained. Do not use these examples as a test set.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

W, H = 16, 32
SHA = "c6960cc030059428362bde3b1af9eb3e1cff9882c42f90de92a7575d96dacdca"
CASES = [
    ("same_carry", (128, 244), (127, 244)),
    ("changed_carry", (128, 244), (125, 244)),
    ("cascade", (999, 0), (999, 1)),
    ("overflow", (10**16 - 1, 0), (10**16 - 1, 1)),
]


def encode(pair, device):
    rows = [[n // 10**j % 10 for n in pair] for j in range(W)]
    return F.one_hot(torch.tensor(rows, device=device), num_classes=10).flatten(1).float()


def decode(model, final):
    digits = model.digit_head(final)                   # [16, 10]
    overflow = model.overflow_head(final[-1:])        # [1, 2]
    scores = torch.cat((digits.flatten(), overflow.flatten()))
    if not torch.isfinite(scores).all().item():
        raise RuntimeError("Non-finite solver logits")
    values = digits.argmax(-1).tolist() + overflow.argmax(-1).tolist()
    return sum(d * 10**j for j, d in enumerate(values))


def dense(model, x):
    """Reference solve. Store one [16,32] tensor for each completed round."""
    h = x.new_zeros((W, H))
    trace = []
    for _ in range(W):
        msg = F.pad(h[:-1], (0, 0, 1, 0))
        h = model.cell(torch.cat((x, msg), dim=1), h)
        trace.append(h)
    return torch.stack(trace)                         # [16, 16, 32]


def replay(model, x, cache, copy=frozenset()):
    """A fresh replay from round 1. Only the old solve is available here.

    Units edit: round r can reach columns 0 through r-1. All other states
    come from deterministic replay. 'copy' forces additional skips inside
    that region. New messages always come from the preceding replay round.
    """
    previous = x.new_zeros((W, H))
    trace = []
    for r in range(1, W + 1):
        current = cache[r-1].clone()                  # old problem, SAME round
        run = [j for j in range(r) if (r, j) not in copy]
        if run:
            msg = F.pad(previous[:-1], (0, 0, 1, 0))
            features = torch.cat((x, msg), dim=1)
            # Select rows BEFORE the GRU. A copied row never enters the cell.
            idx = torch.tensor(run, dtype=torch.long, device=x.device)
            updates = model.cell(features.index_select(0, idx),
                                 previous.index_select(0, idx))
            current.index_copy_(0, idx, updates)
        trace.append(current)
        previous = current
    return torch.stack(trace)


def measured(model, function, *args):
    """Count rows that actually cross the GRU boundary, including batched rows."""
    rows = []
    hook = model.cell.register_forward_pre_hook(
        lambda cell, inputs: rows.append(inputs[0].shape[0]))
    try:
        trace = function(model, *args)
    finally:
        hook.remove()
    return trace, sum(rows)


def label(fresh, truth, copied):
    if fresh != truth:
        raise RuntimeError("Fresh baseline error. Exclude this edit from labeling.")
    return int(copied == truth)


def check_case(model, name, old, new, device, writer):
    before, after = encode(old, device), encode(new, device)
    changed = (before != after).any(dim=1).nonzero().flatten().tolist()
    if changed != [0]:
        raise ValueError("These probes require an edit confined to the units column.")

    cache, original_rows = measured(model, dense, before)
    reference, fresh_rows = measured(model, dense, after)
    exact, exact_rows = measured(model, replay, after, cache)
    truth = sum(new)
    fresh = decode(model, reference[-1])
    if decode(model, cache[-1]) != sum(old) or fresh != truth:
        raise RuntimeError(f"{name}: incorrect base solve. No labels for this edit.")
    if decode(model, exact[-1]) != fresh:
        raise RuntimeError("Deterministic replay failed to reproduce fresh output.")
    torch.testing.assert_close(exact, reference, atol=1e-5, rtol=0)
    if (original_rows, fresh_rows, exact_rows) != (256, 256, 136):
        raise RuntimeError("Unexpected actual GRU row counts.")

    # This distance uses a fresh solve and is for offline analysis ONLY.
    distances = (reference - cache).norm(dim=-1).tolist()
    safe = set()
    print(f"\n{name} | {old} -> {new} | truth = fresh = exact = {truth}")
    print("Actual GRU rows: fresh 256 | exact 136 | each single-copy trial 135")
    for r in range(1, W + 1):
        for j in range(r):
            trial, rows = measured(model, replay, after, cache, {(r, j)})
            if rows != exact_rows - 1 or not torch.equal(trial[r-1, j], cache[r-1, j]):
                raise RuntimeError(f"Intervention failed at round {r}, column {j}.")
            got = decode(model, trial[-1])
            y = label(fresh, truth, got)
            if y:
                safe.add((r, j))
            writer.writerow([name, *old, *new, r, j, truth, fresh, got, y,
                             rows, distances[r-1][j]])
            if j == 1 and r in (2, 8, 16):
                print(f"  Tens R{r:02d} | answer {got} | safe_alone={y}")
            if r == W and j == 1 and name in ('same_carry', 'changed_carry'):
                # Final tens alone must come from the old solution.
                expected = 371 if name == 'same_carry' else 379
                if got != expected:
                    raise RuntimeError(f"Final tens control failed: {got} vs {expected}")

    # Stress test the interaction of choices. The set comes from expensive
    # offline labels. This is not a deployable policy or a speed measurement.
    together, joint_rows = measured(model, replay, after, cache, safe)
    if joint_rows != exact_rows - len(safe):
        raise RuntimeError("Unexpected joint trial row count.")
    joint = decode(model, together[-1])
    print(f"  Individually safe: {len(safe)}/136 | unsafe: {136-len(safe)}")
    print(f"  Copy all individually safe states together: {joint} | "
          f"correct={joint == truth} | actual GRU rows={joint_rows}")
    return [name, truth, len(safe), 136-len(safe), joint, int(joint == truth), joint_rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path("gru_long_carry.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if not args.checkpoint.is_file() or hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != SHA:
        parser.error("Use the original gru_long_carry.pt from GRU_Retraining.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Choose --device cpu for an explicit CPU run.")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    model = nn.Module()
    model.cell = nn.GRUCell(20 + H, H)
    model.digit_head = nn.Linear(H, 10)
    model.overflow_head = nn.Linear(H, 2)
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    folder = Path("runs") / datetime.now(timezone.utc).strftime("reuse25_%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    hardware = torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"
    print(f"Experiment 25A | {hardware} | torch {torch.__version__} | frozen GRU")
    with torch.inference_mode(), (folder / "trials.csv").open("x", newline="") as f, \
            (folder / "joint.csv").open("x", newline="") as g:
        writer, summary = csv.writer(f), csv.writer(g)
        writer.writerow(["case","old_a","old_b","new_a","new_b","round","column_units_first",
                         "truth","fresh","copied_answer","safe_alone","gru_rows","offline_l2_only"])
        summary.writerow(["case","truth","safe_alone_count","unsafe_alone_count",
                          "joint_answer","joint_correct","joint_gru_rows"])
        for case in CASES:
            summary.writerow(check_case(model, *case, device, writer))
    print(f"\nSaved {folder}/trials.csv and joint.csv")
    print("Diagnostic labels only. No controller, timing, training, or reserved tests.")


if __name__ == "__main__":
    main()

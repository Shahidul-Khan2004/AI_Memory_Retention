"""Experiment 10. Train the 8,652-parameter addition solver on CPU.

Run: python sandbox/04_gru/10_train_gru.py
Requires Python 3.10+ and PyTorch 2.x. No previous scripts or checkpoints needed.
Only development results are reported. No controller is trained here.
"""

import argparse
import csv
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

WIDTH = 16
HIDDEN = 32
DATA_SEED = 20261227   # Keep data fixed when changing --seed (initial weights).
NATURAL_GOAL, STRESS_GOAL = 1.0, 1.0
EXAMPLES = [(128, 244), (125, 244), (127, 244), (999, 1),
            (10**WIDTH - 1, 1), (10**WIDTH - 1, 10**WIDTH - 1)]


# ------------------ 1. Data, stored units first ------------------

def make_splits():
    """Avoid duplicate and operand-swapped problems across splits."""
    rng = random.Random(DATA_SEED)
    used = {tuple(sorted(pair)) for pair in EXAMPLES}

    def sample(chain=False):
        while True:
            a, b = [rng.randrange(10**WIDTH) for _ in range(2)]
            if chain:
                # Force a carry, then propagate it through pairs summing to 9.
                # The chain can start at any valid column and reach overflow.
                length = rng.randint(4, WIDTH)
                start = rng.randint(0, WIDTH - length)
                for i in range(start, start + length):
                    p = 10**i
                    x = (a // p) % 10
                    if i == start:
                        x = rng.randint(1, 9)
                        a += (x - (a // p) % 10) * p
                        y = rng.randint(10 - x, 9)
                    else:
                        y = 9 - x
                    b += (y - (b // p) % 10) * p
            key = tuple(sorted((a, b)))
            if key not in used:
                used.add(key)
                return a, b

    train = [sample() for _ in range(8000)] + [sample(True) for _ in range(2000)]
    return {
        "train": train,
        "natural_dev": [sample() for _ in range(1000)],
        "stress_dev": [sample(True) for _ in range(500)],
        # Reserved only. No training, selection or metric uses these examples.
        "natural_test": [sample() for _ in range(2000)],
        "stress_test": [sample(True) for _ in range(500)],
    }


def make_batch(pairs):
    """Build inputs and separate labels. No carry is ever an input feature."""
    numbers = torch.tensor(pairs, dtype=torch.long)
    places = 10 ** torch.arange(WIDTH, dtype=torch.long)
    digits = (numbers[:, None, :] // places[None, :, None]) % 10
    x = F.one_hot(digits, num_classes=10).flatten(2).float()  # [B,16,20]

    # At each round the arithmetic teacher also reads LAST round's carries.
    # These labels are only used to compute the training loss.
    local = digits.sum(dim=-1)
    incoming = torch.zeros_like(local)
    digit_targets, carry_targets = [], []
    for _ in range(WIDTH):
        total = local + incoming
        outgoing = total // 10
        digit_targets.append(total % 10)
        carry_targets.append(outgoing)
        incoming = F.pad(outgoing[:, :-1], (1, 0))
    d = torch.stack(digit_targets, dim=1)  # [B,round,column]
    c = torch.stack(carry_targets, dim=1)
    # Independent check against integer addition, including the 17th digit.
    reconstructed = (d[:, -1] * places).sum(1) + c[:, -1, -1] * (10**WIDTH)
    if not torch.equal(reconstructed, numbers.sum(1)):
        raise RuntimeError("Generated targets failed the integer addition check.")
    return x, d, c


# ------------------ 2. Same GRU and output heads as 04 ------------------

class ColumnSolver(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRUCell(20 + HIDDEN, HIDDEN)
        self.digit_head = nn.Linear(HIDDEN, 10)
        self.overflow_head = nn.Linear(HIDDEN, 2)

    def forward(self, x, rounds=WIDTH, all_rounds=False):
        """x has shape [batch, width, 20]. All columns update synchronously."""
        batch, width, _ = x.shape
        h = x.new_zeros(batch, width, HIDDEN)
        states = []
        for _ in range(rounds):
            message = F.pad(h[:, :-1], (0, 0, 1, 0))
            inputs = torch.cat((x, message), dim=-1)
            h = self.cell(inputs.reshape(-1, 20 + HIDDEN),
                          h.reshape(-1, HIDDEN)).reshape(batch, width, HIDDEN)
            if all_rounds:
                states.append(h)

        if all_rounds:
            # Reuse the overflow head to supervise carries at EVERY column.
            # This adds no parameters. Only hidden vectors travel between cells.
            trace = torch.stack(states, dim=1)
            return self.digit_head(trace), self.overflow_head(trace)
        return self.digit_head(h), self.overflow_head(h[:, -1])


def ce(logits, target):
    # Cross-entropy takes raw logits and integer class labels.
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))


def training_loss(model, x, d, c, rounds):
    scores, carry = model(x, rounds=rounds, all_rounds=True)
    # Early curriculum rounds have provisional targets, aligned to that round.
    digit_loss = ce(scores[:, -1], d[:, rounds - 1])
    overflow_loss = ce(carry[:, -1, -1], c[:, rounds - 1, -1])
    auxiliary = ce(scores, d[:, :rounds]) + ce(carry, c[:, :rounds])
    return digit_loss + overflow_loss + 0.5 * auxiliary


@torch.inference_mode()
def evaluate(model, data, batch_size):
    """Always run all 16 rounds. Every digit AND overflow must match."""
    model.eval()
    x, d, c = data
    total_loss = 0.0
    digit_hits = overflow_hits = whole_hits = 0
    for start in range(0, len(x), batch_size):
        s = slice(start, start + batch_size)
        scores, overflow = model(x[s])
        truth, bit = d[s, -1], c[s, -1, -1]
        total_loss += len(truth) * (ce(scores, truth) + ce(overflow, bit)).item()
        ok = scores.argmax(-1) == truth
        bit_ok = overflow.argmax(-1) == bit
        digit_hits += int(ok.sum())
        overflow_hits += int(bit_ok.sum())
        whole_hits += int((ok.all(dim=1) & bit_ok).sum())
    return dict(loss=total_loss / len(x), digit=digit_hits / (len(x) * WIDTH),
                overflow=overflow_hits / len(x), whole=whole_hits / len(x),
                correct=whole_hits, count=len(x))


@torch.inference_mode()
def examples(model):
    x, _, _ = make_batch(EXAMPLES)
    scores, overflow = model(x.to(next(model.parameters()).device))
    digits = scores.argmax(-1).tolist()
    bits = overflow.argmax(-1).tolist()
    lines = []
    for (a, b), row, bit in zip(EXAMPLES, digits, bits):
        predicted = int(str(bit) + "".join(map(str, reversed(row))))
        lines.append(f"{a} + {b} -> {predicted}  expected {a+b}  "
                     f"{'OK' if predicted == a+b else 'WRONG'}")
    return lines


def report(name, metrics):
    return (f"{name}: digits {metrics['digit']:.3%} | overflow {metrics['overflow']:.2%} | "
            f"whole {metrics['correct']}/{metrics['count']} ({metrics['whole']:.2%}) | "
            f"final loss {metrics['loss']:.5f}")


# ------------------ 3. Training and checkpoint selection ------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80, help="Maximum epochs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    device = torch.device(args.device)
    if min(args.epochs, args.batch_size, args.threads) < 1 or not (0 < args.lr < math.inf):
        parser.error("Epochs, batch size, threads and learning rate must be positive.")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    shuffle = torch.Generator().manual_seed(DATA_SEED + 1)
    run = Path(__file__).resolve().parent / "runs" / datetime.now().strftime("gru_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    checkpoint = run / "best_model.pt"
    config = dict(vars(args), data_seed=DATA_SEED, width=WIDTH, hidden=HIDDEN,
                  torch_version=str(torch.__version__), required_streak=3, natural_goal=NATURAL_GOAL, stress_goal=STRESS_GOAL)
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    splits = make_splits()
    # Retain the pair identities so future edit experiments can guard against overlap.
    (run / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    x, d, c = make_batch(splits["train"])
    natural = make_batch(splits["natural_dev"])
    stress = make_batch(splits["stress_dev"])
    if args.device == "cuda":
        x, d, c = (t.to(device) for t in (x, d, c))
        natural = tuple(t.to(device) for t in natural)
        stress = tuple(t.to(device) for t in stress)
    model = ColumnSolver().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    params = sum(p.numel() for p in model.parameters())
    assert params == 8652
    print(f"PyTorch {torch.__version__} | {device} | {args.threads} threads | {params:,} parameters")
    print("16 digits | train 8,000 random + 2,000 long carries | dev 1,000 random + 500 long carries")
    print("Training rounds increase 2 -> 4 -> 8 -> 16. Development always uses 16.")
    print("Targets: 100% natural and 100% stress whole-answer accuracy for 3 consecutive epochs.")
    print("Outputs:", run, flush=True)
    best = None
    streak = 0
    started = time.perf_counter()
    with (run / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_rounds", "lr", "train_objective",
                         "dev_loss", "dev_digits", "dev_overflow", "dev_whole",
                         "stress_loss", "stress_digits", "stress_overflow", "stress_whole",
                         "seconds", "saved"])
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            rounds = 2 if epoch <= 3 else 4 if epoch <= 6 else 8 if epoch <= 9 else WIDTH
            lr = args.lr * (1 if epoch <= 35 else 0.4 if epoch <= 60 else 0.15)
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            objective = 0.0
            for idx in torch.randperm(len(x), generator=shuffle).split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = training_loss(model, x[idx], d[idx], c[idx], rounds)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                objective += loss.item() * len(idx)
            objective /= len(x)

            # Post-update evaluation. Only development sets influence model selection.
            n = evaluate(model, natural, args.batch_size)
            s = evaluate(model, stress, args.batch_size)
            met = n["whole"] >= NATURAL_GOAL and s["whole"] >= STRESS_GOAL
            streak = streak + 1 if met and rounds == WIDTH else 0
            # Prefer checkpoints meeting both goals, then maximize the weaker
            # of the two accuracies, then their mean, then minimize loss.
            score = (met, min(n["whole"], s["whole"]), n["whole"] + s["whole"],
                     -n["loss"] - s["loss"])
            improved = best is None or score > best
            if improved:
                best = score
                tmp = run / "best_model.tmp"
                torch.save(dict(model_state_dict=model.state_dict(), epoch=epoch,
                                config=config, natural_dev=n, stress_dev=s), tmp)
                tmp.replace(checkpoint)
            if epoch == 22:
                torch.save(dict(model_state_dict=model.state_dict(), epoch=epoch, config=config,
                                natural_dev=n, stress_dev=s), run / "epoch22_control.pt")
            elapsed = time.perf_counter() - start
            writer.writerow([epoch, rounds, lr, objective,
                             *[m[k] for m in (n, s) for k in ("loss", "digit", "overflow", "whole")],
                             elapsed, int(improved)])
            f.flush()
            print(f"Epoch {epoch:02d} | rounds {rounds:2d} | train {objective:.4f} | "
                  f"dev digits {n['digit']:.2%} | whole {n['whole']:.2%} | "
                  f"stress whole {s['whole']:.2%} | {elapsed:.1f}s"
                  f"{'  * saved' if improved else ''}", flush=True)
            if streak >= 3:
                break

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    n = evaluate(model, natural, args.batch_size)
    s = evaluate(model, stress, args.batch_size)
    for key, m in (("natural_dev", n), ("stress_dev", s)):
        if (saved[key]["correct"] != m["correct"] or
                not math.isclose(saved[key]["loss"], m["loss"], rel_tol=1e-5, abs_tol=1e-7)):
            raise RuntimeError("Reloaded checkpoint metrics differ from the saved evaluation.")
    status = "Both goals met on the selected epoch" if n["whole"] >= NATURAL_GOAL and s["whole"] >= STRESS_GOAL else "Below at least one goal"
    summary = "\n".join([
        "=== Experiment 10 | reloaded best checkpoint ===",
        f"PyTorch {torch.__version__} {device} | seed {args.seed} | {params:,} parameters",
        f"Best epoch {saved['epoch']} of {epoch} completed | elapsed {time.perf_counter()-started:.1f}s",
        report("Natural dev", n), report("Stress dev", s),
        f"{status}. Ending streak: {streak}. Test sets were not evaluated.",
        "Examples (padded to 16 input digits):", *examples(model),
    ])
    (run / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary)
    print("Final consecutive perfect dev epochs:", streak)
    print("Checkpoint:", checkpoint)
    print("Share:", run / "summary.txt")


if __name__ == "__main__":
    main()

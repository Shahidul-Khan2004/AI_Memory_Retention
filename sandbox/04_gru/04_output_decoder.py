"""Experiment 04A, part 5. Decode column states with an untrained GRU and two heads.

Run directly with PyTorch. Python arithmetic supplies labels for evaluation only.
"""
import torch
from torch import nn
import torch.nn.functional as F


def encode(a, b):
    if not a or len(a) != len(b) or any(c not in "0123456789" for c in a + b):
        raise ValueError("Use two equally wide decimal strings.")
    pairs = [[int(x), int(y)] for x, y in zip(reversed(a), reversed(b))]
    return F.one_hot(torch.tensor(pairs), num_classes=10).flatten(1).float()


class ColumnSolver(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep the GRU first so seed 42 reproduces the previous experiment.
        self.cell = nn.GRUCell(52, 32)
        self.digit_head = nn.Linear(32, 10)
        self.overflow_head = nn.Linear(32, 2)

    def forward(self, digits):
        width = digits.shape[0]
        h = digits.new_zeros(width, 32)
        for _ in range(width):
            message = torch.zeros_like(h)
            message[1:] = h[:-1]
            x = torch.cat([digits, message], dim=1)
            h = self.cell(x, h)

        # All rows share one digit classifier. Only the highest row emits overflow.
        digit_logits = self.digit_head(h)          # (width, 10)
        overflow_logits = self.overflow_head(h[-1])  # (2,)
        return digit_logits, overflow_logits, h


def format_prediction(digits, overflow):
    # The units row comes first internally. Print the highest digit first.
    body = "".join(str(d) for d in reversed(digits))
    return ("1" if overflow else "") + body


def labels(a, b):
    # Used only after prediction. The solver never receives these values.
    full = str(int(a) + int(b)).zfill(len(a) + 1)
    return [int(d) for d in reversed(full[1:])], int(full[0])


def inspect_prediction(model, a, b):
    scores, overflow_scores, h = model(encode(a, b))
    predicted = scores.argmax(dim=1).tolist()
    overflow = overflow_scores.argmax().item()
    result = format_prediction(predicted, overflow)
    targets, overflow_target = labels(a, b)
    expected = format_prediction(targets, overflow_target)

    print(f"\n{a} + {b} | untrained prediction {result} | correct sum {expected}")
    print("Hidden, digit logits, overflow logits:", tuple(h.shape),
          tuple(scores.shape), tuple(overflow_scores.shape))
    print("Units logits for digits 0 to 9:", [round(x, 4) for x in scores[0].tolist()])
    print("Position    Predicted  Target   Runner-up   Logit gap")
    for i, row in enumerate(scores):
        values, ids = row.topk(2)
        gap = (values[0] - values[1]).item()
        print(f"{10**i:>8} {predicted[i]:>11} {targets[i]:>7} {ids[1].item():>11} {gap:>11.6f}")
    print(f"Overflow {overflow:>11} {overflow_target:>7}")
    print("Whole answer correct:", result == expected)
    return h, scores


@torch.no_grad()
def main():
    torch.manual_seed(42)
    model = ColumnSolver().eval()
    print("PyTorch", torch.__version__, "on CPU. Random weights, no training.")
    print("Trainable parameters:", sum(p.numel() for p in model.parameters()))
    old_h, old_scores = inspect_prediction(model, "128", "244")
    new_h, new_scores = inspect_prediction(model, "125", "244")

    print("\nSame final states as the messages-ON experiment, now with digit predictions.")
    distances = (new_h - old_h).norm(dim=1)
    for i, name in enumerate(("Units", "Tens", "Hundreds")):
        print(f"{name:>8} | distance {distances[i].item():.6f} | "
              f"digit {old_scores[i].argmax().item()} -> {new_scores[i].argmax().item()}")

    # Overflow and digit ordering can be tested even before a model learns.
    assert format_prediction([2, 7, 3], 0) == "372"
    assert format_prediction([0, 0, 0], 1) == "1000"
    assert labels("999", "001") == ([0, 0, 0], 1)
    inspect_prediction(model, "999", "001")
    print("\nPASS: output ordering and overflow formatting. Accuracy requires training.")


if __name__ == "__main__":
    main()

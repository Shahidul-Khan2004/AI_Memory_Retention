"""Build and verify the complete 200-example single-column decimal addition dataset."""

import torch


def build_dataset() -> tuple[torch.Tensor, torch.Tensor]:
    """Generate all 200 (digit_a, digit_b, carry_in) combinations and their exact sums.

    Returns:
        inputs: Float32 tensor of shape (200, 3) with [digit_a, digit_b, carry_in].
        targets: Long (int64) tensor of shape (200,) with class labels 0..19.
    """
    rows: list[list[float]] = []
    labels: list[int] = []

    # Enumerate every valid combination: 10 * 10 * 2 = 200 examples.
    for digit_a in range(10):
        for digit_b in range(10):
            for carry_in in range(2):
                rows.append([float(digit_a), float(digit_b), float(carry_in)])
                # Mathematical addition is used ONLY to create ground-truth labels.
                labels.append(digit_a + digit_b + carry_in)

    # nn.Linear expects floating-point inputs (float32).
    inputs = torch.tensor(rows, dtype=torch.float32)

    # nn.CrossEntropyLoss expects integer class indices with dtype torch.long (int64).
    targets = torch.tensor(labels, dtype=torch.long)

    verify_dataset(inputs, targets)
    return inputs, targets


def verify_dataset(inputs: torch.Tensor, targets: torch.Tensor) -> None:
    """Confirm shapes, dtypes, uniqueness of all 200 combinations, and label correctness."""
    if inputs.shape != (200, 3):
        raise ValueError(f"Expected inputs shape (200, 3), got {tuple(inputs.shape)}")
    if targets.shape != (200,):
        raise ValueError(f"Expected targets shape (200,), got {tuple(targets.shape)}")
    if inputs.dtype != torch.float32:
        raise ValueError(f"Expected inputs dtype float32, got {inputs.dtype}")
    if targets.dtype != torch.long:
        raise ValueError(f"Expected targets dtype int64 (torch.long), got {targets.dtype}")

    expected_combos = {
        (a, b, c) for a in range(10) for b in range(10) for c in range(2)
    }

    seen_combos: set[tuple[int, int, int]] = set()
    for row, label in zip(inputs.tolist(), targets.tolist()):
        a, b, c = (int(row[0]), int(row[1]), int(row[2]))
        combo = (a, b, c)
        if combo in seen_combos:
            raise ValueError(f"Duplicate combination found: {combo}")
        seen_combos.add(combo)

        expected_sum = a + b + c
        if not (0 <= label <= 19) or label != expected_sum:
            raise ValueError(
                f"Incorrect label for {combo}: got {label}, expected {expected_sum}"
            )

    if seen_combos != expected_combos:
        missing = expected_combos - seen_combos
        extra = seen_combos - expected_combos
        raise ValueError(f"Dataset mismatch: missing={len(missing)}, extra={len(extra)}")


if __name__ == "__main__":
    x, y = build_dataset()
    print(f"Verified dataset: inputs shape={tuple(x.shape)} ({x.dtype}), targets shape={tuple(y.shape)} ({y.dtype})")
    print(f"Unique combinations: {len({tuple(row) for row in x.tolist()})}")
    print(f"Label range: {int(y.min().item())} to {int(y.max().item())}")

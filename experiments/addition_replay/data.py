"""Complete 200-example single-column decimal addition dataset."""

from __future__ import annotations

import torch

EXPECTED_NUM_EXAMPLES = 200
INPUT_DIM = 3
NUM_CLASSES = 20


def build_dataset() -> tuple[torch.Tensor, torch.Tensor]:
    """Generate all 200 ordered triples (a, b, carry_in) and exact sums 0..19.

    Returns:
        inputs: float32 tensor of shape (200, 3) containing [a, b, carry_in].
        targets: long (int64) tensor of shape (200,) containing a + b + carry_in.
    """
    rows: list[list[float]] = []
    labels: list[int] = []

    for digit_a in range(10):
        for digit_b in range(10):
            for carry_in in range(2):
                rows.append([float(digit_a), float(digit_b), float(carry_in)])
                # Exact integer arithmetic is used only for labels and verification.
                labels.append(digit_a + digit_b + carry_in)

    inputs = torch.tensor(rows, dtype=torch.float32)
    targets = torch.tensor(labels, dtype=torch.long)
    verify_dataset(inputs, targets)
    return inputs, targets


def verify_dataset(inputs: torch.Tensor, targets: torch.Tensor) -> None:
    """Validate shapes, dtypes, domain coverage, uniqueness, and target labels."""
    if inputs.shape != (EXPECTED_NUM_EXAMPLES, INPUT_DIM):
        raise ValueError(
            f"Expected inputs shape ({EXPECTED_NUM_EXAMPLES}, {INPUT_DIM}), got {tuple(inputs.shape)}"
        )
    if targets.shape != (EXPECTED_NUM_EXAMPLES,):
        raise ValueError(
            f"Expected targets shape ({EXPECTED_NUM_EXAMPLES},), got {tuple(targets.shape)}"
        )
    if inputs.dtype != torch.float32:
        raise ValueError(f"Expected inputs dtype torch.float32, got {inputs.dtype}")
    if targets.dtype != torch.long:
        raise ValueError(f"Expected targets dtype torch.long, got {targets.dtype}")

    expected_triples = {
        (a, b, c) for a in range(10) for b in range(10) for c in range(2)
    }
    seen_triples: set[tuple[int, int, int]] = set()

    for row, label in zip(inputs.tolist(), targets.tolist()):
        if any(value != int(value) for value in row):
            raise ValueError(f"Non-integer input value encountered: {row}")
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        triple = (a, b, c)
        if triple not in expected_triples:
            raise ValueError(f"Out-of-domain input triple: {triple}")
        if triple in seen_triples:
            raise ValueError(f"Duplicate input triple: {triple}")
        seen_triples.add(triple)

        expected_sum = a + b + c
        if not (0 <= label < NUM_CLASSES) or label != expected_sum:
            raise ValueError(
                f"Incorrect target for {triple}: got {label}, expected {expected_sum}"
            )

    if seen_triples != expected_triples:
        missing = expected_triples - seen_triples
        extra = seen_triples - expected_triples
        raise ValueError(
            f"Incomplete dataset coverage: missing={len(missing)}, extra={len(extra)}"
        )

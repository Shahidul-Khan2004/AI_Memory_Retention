"""Single-column neural addition classifier and safe checkpoint utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .data import build_dataset

EXPECTED_PARAMETER_COUNT = 788
EXPECTED_STATE_KEYS = frozenset(
    {
        "hidden_layer.weight",
        "hidden_layer.bias",
        "output_layer.weight",
        "output_layer.bias",
    }
)
EXPECTED_SHAPES: dict[str, tuple[int, ...]] = {
    "hidden_layer.weight": (32, 3),
    "hidden_layer.bias": (32,),
    "output_layer.weight": (20, 32),
    "output_layer.bias": (20,),
}


class AdditionColumnNet(nn.Module):
    """MLP mapping (digit_a, digit_b, carry_in) -> (logits[20], post_relu[32])."""

    def __init__(self) -> None:
        super().__init__()
        # (3 * 32) + 32 = 128 trainable parameters.
        self.hidden_layer = nn.Linear(in_features=3, out_features=32)
        self.relu = nn.ReLU()
        # (32 * 20) + 20 = 660 trainable parameters. Total = 788.
        self.output_layer = nn.Linear(in_features=32, out_features=20)
        count = count_trainable_parameters(self)
        if count != EXPECTED_PARAMETER_COUNT:
            raise AssertionError(
                f"Expected {EXPECTED_PARAMETER_COUNT} trainable parameters, got {count}"
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw class logits (batch, 20) and post-ReLU activations (batch, 32)."""
        hidden_activations = self.relu(self.hidden_layer(x))
        logits = self.output_layer(hidden_activations)
        return logits, hidden_activations


def count_trainable_parameters(model: nn.Module) -> int:
    """Count parameters with requires_grad=True."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file without loading it all at once."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_state_dict(state_dict: Any) -> dict[str, torch.Tensor]:
    """Check that a loaded checkpoint matches AdditionColumnNet's exact schema."""
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Expected checkpoint state_dict mapping, got {type(state_dict).__name__}"
        )
    keys = set(state_dict.keys())
    if keys != EXPECTED_STATE_KEYS:
        missing = sorted(EXPECTED_STATE_KEYS - keys)
        extra = sorted(keys - EXPECTED_STATE_KEYS)
        raise ValueError(
            f"Checkpoint key mismatch: missing={missing}, extra={extra}"
        )

    validated: dict[str, torch.Tensor] = {}
    for key, expected_shape in EXPECTED_SHAPES.items():
        tensor = state_dict[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Checkpoint entry {key!r} is not a torch.Tensor")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Checkpoint entry {key!r} shape mismatch: "
                f"expected {expected_shape}, got {tuple(tensor.shape)}"
            )
        if tensor.dtype != torch.float32:
            raise ValueError(
                f"Checkpoint entry {key!r} dtype mismatch: "
                f"expected torch.float32, got {tensor.dtype}"
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"Checkpoint entry {key!r} contains NaN or Inf values")
        validated[key] = tensor
    return validated


def load_model(
    weights_path: Path,
    device: torch.device | str = "cpu",
    *,
    freeze: bool = True,
) -> tuple[AdditionColumnNet, str]:
    """Safely load AdditionColumnNet weights onto device (default CPU) and return (model, sha256)."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    target_device = torch.device(device)
    file_hash = sha256_file(path)

    # Load safely onto CPU first, validate schema, then move to target device.
    raw_state = torch.load(path, map_location="cpu", weights_only=True)
    state_dict = validate_state_dict(raw_state)

    model = AdditionColumnNet()
    model.load_state_dict(state_dict, strict=True)
    model = model.to(target_device)
    model.eval()
    if freeze:
        for param in model.parameters():
            param.requires_grad_(False)
    return model, file_hash


def verify_model_on_dataset(
    model: AdditionColumnNet,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate model on all 200 (a, b, carry_in) combinations and return diagnostics."""
    target_device = torch.device(device)
    inputs, targets = build_dataset()
    inputs = inputs.to(target_device)
    targets = targets.to(target_device)

    criterion = nn.CrossEntropyLoss()
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            logits, hidden = model(inputs)
            loss = float(criterion(logits, targets).item())
            preds = torch.argmax(logits, dim=1)
            correct_mask = preds == targets
            correct = int(correct_mask.sum().item())
            total = int(targets.numel())
            always_zero_hidden = (
                (hidden == 0).all(dim=0).nonzero().flatten().cpu().tolist()
            )
            incorrect: list[dict[str, int]] = []
            if correct != total:
                bad_indices = (~correct_mask).nonzero().flatten().cpu().tolist()
                for idx in bad_indices:
                    a, b, c = (int(v) for v in inputs[idx].cpu().tolist())
                    incorrect.append(
                        {
                            "a": a,
                            "b": b,
                            "carry_in": c,
                            "predicted": int(preds[idx].item()),
                            "expected": int(targets[idx].item()),
                        }
                    )
    finally:
        if was_training:
            model.train()

    return {
        "device": str(target_device),
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "passed": correct == total,
        "loss": loss,
        "incorrect_count": total - correct,
        "incorrect_examples": incorrect[:20],
        "always_zero_hidden_indices": [int(i) for i in always_zero_hidden],
    }

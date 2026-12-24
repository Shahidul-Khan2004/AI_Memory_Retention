"""Reproducible training command for AdditionColumnNet (no sandbox imports)."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .data import build_dataset
from .model import (
    EXPECTED_PARAMETER_COUNT,
    AdditionColumnNet,
    count_trainable_parameters,
    load_model,
    sha256_file,
    verify_model_on_dataset,
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "runs" / "training"
SEED = 42
LEARNING_RATE = 0.01
MAX_EPOCHS = 5000
LOG_EVERY = 100
EARLY_STOP_PATIENCE = 50


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters matching the historical Experiment 02 recipe."""

    seed: int = SEED
    learning_rate: float = LEARNING_RATE
    max_epochs: int = MAX_EPOCHS
    early_stop_patience: int = EARLY_STOP_PATIENCE
    log_every: int = LOG_EVERY
    device: str = "cpu"


def resolve_device(requested: str = "cpu") -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' into a torch.device."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return device


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> tuple[int, float]:
    """Return (correct_count, accuracy_fraction) from raw logits."""
    preds = torch.argmax(logits, dim=1)
    correct = int((preds == targets).sum().item())
    return correct, correct / targets.numel()


def _safe_rel_label(path: Path) -> str:
    """Return a repo-relative path or basename to avoid recording private absolute paths."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        return str(path.resolve().relative_to(repo_root))
    except ValueError:
        return path.name


def train_model(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config: TrainConfig | None = None,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train AdditionColumnNet on all 200 triples, evaluating post-update weights.

    Unlike the historical sandbox script (which logged pre-update loss and accuracy
    while saving post-update weights), this loop evaluates in eval() mode with
    gradients disabled AFTER optimizer.step() so logged metrics match the saved
    checkpoint state directly.
    """
    cfg = config or TrainConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(1)

    # Seed and initialize on CPU first to match the historical initialization order.
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    model = AdditionColumnNet()
    param_count = count_trainable_parameters(model)
    if param_count != EXPECTED_PARAMETER_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_PARAMETER_COUNT} trainable parameters, got {param_count}"
        )

    initial_path = out_dir / "initial_model.pt"
    torch.save(copy.deepcopy(model.state_dict()), initial_path)
    initial_sha256 = sha256_file(initial_path)

    model = model.to(device)
    inputs, targets = build_dataset()
    inputs = inputs.to(device)
    targets = targets.to(device)
    total_examples = int(targets.numel())

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    history: list[dict[str, float | int]] = []

    # Epoch 0: evaluate untrained parameters before any optimizer step.
    model.eval()
    with torch.no_grad():
        init_logits, _ = model(inputs)
        init_loss = float(criterion(init_logits, targets).item())
        init_correct, init_acc = compute_accuracy(init_logits, targets)

    history.append(
        {
            "epoch": 0,
            "loss": init_loss,
            "accuracy": init_acc,
            "correct": init_correct,
            "total": total_examples,
            "consecutive_perfect": 0,
        }
    )

    best_acc = init_acc
    best_loss = init_loss
    best_epoch = 0
    best_correct = init_correct
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    consecutive_perfect = 0
    stopped_early = False

    if verbose:
        print(
            f"Training AdditionColumnNet ({param_count} params) on {device} "
            f"(seed={cfg.seed}, lr={cfg.learning_rate}, max_epochs={cfg.max_epochs})"
        )
        print(
            f"Epoch    0: loss={init_loss:.6f}, "
            f"accuracy={init_acc * 100:6.2f}% ({init_correct}/{total_examples})"
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_ns = time.perf_counter_ns()

    last_epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        last_epoch = epoch
        model.train()
        optimizer.zero_grad()
        logits, _ = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        # Post-update evaluation: inspect the exact weights that could be saved below.
        model.eval()
        with torch.no_grad():
            updated_logits, _ = model(inputs)
            loss_val = float(criterion(updated_logits, targets).item())
            correct, acc = compute_accuracy(updated_logits, targets)

        if correct == total_examples:
            consecutive_perfect += 1
        else:
            consecutive_perfect = 0

        if (acc > best_acc) or (acc == best_acc and loss_val < best_loss):
            best_acc = acc
            best_loss = loss_val
            best_correct = correct
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        history.append(
            {
                "epoch": epoch,
                "loss": loss_val,
                "accuracy": acc,
                "correct": correct,
                "total": total_examples,
                "consecutive_perfect": consecutive_perfect,
            }
        )

        if verbose and (epoch % cfg.log_every == 0):
            print(
                f"Epoch {epoch:4d}/{cfg.max_epochs}: "
                f"loss={loss_val:.6f}, accuracy={acc * 100:6.2f}% ({correct}/{total_examples}), "
                f"consecutive_100%={consecutive_perfect}"
            )

        if consecutive_perfect >= cfg.early_stop_patience:
            stopped_early = True
            if verbose:
                print(
                    f"Early stopping at epoch {epoch}: {cfg.early_stop_patience} "
                    "consecutive post-update checks at 200/200."
                )
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = (time.perf_counter_ns() - start_ns) / 1e9

    best_path = out_dir / "best_model.pt"
    torch.save(best_state, best_path)

    history_path = out_dir / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "loss",
                "accuracy",
                "correct",
                "total",
                "consecutive_perfect",
            ],
        )
        writer.writeheader()
        writer.writerows(history)

    # Reload from disk on CPU and recompute accuracy and loss to confirm fidelity.
    reloaded_model, best_sha256 = load_model(best_path, device="cpu", freeze=True)
    reloaded_eval = verify_model_on_dataset(reloaded_model, device="cpu")
    loss_diff_vs_logged = abs(reloaded_eval["loss"] - best_loss)

    summary: dict[str, Any] = {
        "schema_version": 1,
        "config": asdict(cfg),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None,
            "threads": torch.get_num_threads() if device.type == "cpu" else None,
        },
        "parameter_count": param_count,
        "logging_convention": "post_update_eval",
        "historical_convention_note": (
            "The original sandbox training script logged loss and accuracy from the "
            "forward pass BEFORE optimizer.step() while saving weights AFTER optimizer.step() "
            "(for example, logged 0.190034 vs 0.189634 when re-evaluating the saved file). "
            "This tracked trainer evaluates AFTER optimizer.step() so logged metrics match "
            "the saved checkpoint state."
        ),
        "stopped_early": stopped_early,
        "epochs_run": last_epoch,
        "elapsed_seconds": round(elapsed_sec, 6),
        "initial_checkpoint": {
            "file": _safe_rel_label(initial_path),
            "sha256": initial_sha256,
        },
        "best_checkpoint": {
            "file": _safe_rel_label(best_path),
            "sha256": best_sha256,
            "best_epoch": best_epoch,
            "logged_post_update_correct": best_correct,
            "logged_post_update_accuracy": best_acc,
            "logged_post_update_loss": best_loss,
        },
        "reloaded_cpu_evaluation": reloaded_eval,
        "loss_abs_diff_reloaded_vs_logged": loss_diff_vs_logged,
        "exact_fit_only_note": (
            "All 200 valid (a, b, carry_in) triples appear in training. "
            "200/200 verifies exhaustive local fit, not generalization to unseen inputs."
        ),
    }

    summary_path = out_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if verbose:
        print(
            f"Reloaded CPU check: {reloaded_eval['correct']}/{reloaded_eval['total']} "
            f"(loss={reloaded_eval['loss']:.6f}, logged={best_loss:.6f}, "
            f"|diff|={loss_diff_vs_logged:.2e})"
        )
        print(f"Checkpoint SHA-256: {best_sha256}")
        if not math.isclose(reloaded_eval["loss"], best_loss, rel_tol=0.0, abs_tol=1e-5):
            print(
                "Note: small numeric difference between training device loss and "
                "reloaded CPU loss is expected across CPU/GPU kernels."
            )
        print(f"Saved training artifacts in {out_dir}")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train AdditionColumnNet on all 200 single-column addition triples."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for checkpoints and training logs (default: runs/training).",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        default="cpu",
        help="Training device (default: cpu for reproducible laptop runs).",
    )
    args = parser.parse_args(argv)

    cfg = TrainConfig(
        seed=args.seed,
        learning_rate=args.lr,
        max_epochs=args.max_epochs,
        early_stop_patience=args.patience,
        device=args.device,
    )
    summary = train_model(output_dir=args.output_dir, config=cfg, verbose=True)
    return 0 if summary["reloaded_cpu_evaluation"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

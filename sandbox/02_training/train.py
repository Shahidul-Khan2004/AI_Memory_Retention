"""Train AdditionColumnNet on all 200 single-column decimal addition combinations."""

import copy
import csv
import time
from pathlib import Path

import matplotlib

# Use a non-interactive backend so charts save cleanly without requiring a display window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from dataset import build_dataset
from model import AdditionColumnNet

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SEED = 42
LEARNING_RATE = 0.01
MAX_EPOCHS = 5000
LOG_EVERY = 100
EARLY_STOP_PATIENCE = 50


def select_device() -> torch.device:
    """Prefer CUDA GPU when available; otherwise fall back to CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Selected device: {device} ({gpu_name})")
    else:
        device = torch.device("cpu")
        print("Selected device: cpu (CUDA unavailable; GPU name: None)")
    return device


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> tuple[int, float]:
    """Return (correct_count, accuracy_fraction) from raw class logits."""
    # argmax picks the index (0..19) with the largest score for each example.
    predictions = torch.argmax(logits, dim=1)
    correct = int((predictions == targets).sum().item())
    accuracy = correct / targets.numel()
    return correct, accuracy


def save_plots(history: list[dict[str, float | int]]) -> tuple[Path, Path]:
    """Generate separate loss and accuracy curves from training history."""
    epochs = [int(row["epoch"]) for row in history]
    losses = [float(row["loss"]) for row in history]
    accuracies = [float(row["accuracy"]) * 100.0 for row in history]

    # Plot 1: Cross-entropy loss over epochs.
    loss_path = OUTPUT_DIR / "loss_curve.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, losses, color="#1f77b4", linewidth=2)
    ax.set_title("Training Loss vs. Epoch (All 200 Single-Column Combinations)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150)
    plt.close(fig)

    # Plot 2: Accuracy over epochs (explicitly labeled as full training-set accuracy).
    acc_path = OUTPUT_DIR / "accuracy_curve.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, accuracies, color="#2ca02c", linewidth=2)
    ax.set_title("Training-Set Accuracy vs. Epoch (All 200 Combinations, Not Unseen Data)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Accuracy (%)")
    ax.set_ylim(-2, 105)
    ax.axhline(100.0, color="#666666", linestyle=":", linewidth=1)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)

    return loss_path, acc_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()

    # Match Experiment 01's exact initialization sequence by seeding and creating the
    # model on CPU first, then moving the initialized weights onto the selected device.
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    model = AdditionColumnNet()

    # Save the exact untrained weights on CPU before training begins.
    initial_weights_path = OUTPUT_DIR / "initial_model.pt"
    torch.save(copy.deepcopy(model.state_dict()), initial_weights_path)

    # Move the model to the selected device (RTX 4060 GPU if CUDA is available, else CPU).
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model trainable parameters: {total_params}")

    # Build and verify all 200 combinations, then move tensors to the SAME device as model.
    inputs, targets = build_dataset()
    inputs = inputs.to(device)
    targets = targets.to(device)
    total_examples = targets.numel()
    print(f"Dataset verified: {total_examples} unique examples on {inputs.device}")

    # CrossEntropyLoss applies LogSoftmax + negative log-likelihood internally,
    # so we pass raw logits directly (NO Softmax before CrossEntropyLoss).
    criterion = nn.CrossEntropyLoss()

    # Adam adapts the step size per parameter using running averages of gradients.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history: list[dict[str, float | int]] = []

    # Measure loss and accuracy BEFORE any weight updates (epoch 0).
    model.eval()
    with torch.no_grad():
        init_logits, _ = model(inputs)
        init_loss = float(criterion(init_logits, targets).item())
        init_correct, init_acc = compute_accuracy(init_logits, targets)

    print(
        f"\nBefore training (Epoch 0): "
        f"loss={init_loss:.4f}, accuracy={init_acc * 100:.2f}% ({init_correct}/{total_examples})"
    )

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
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    consecutive_perfect = 0
    stopped_early = False

    # Synchronize CUDA before starting the timer so GPU work is timed accurately.
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    model.train()
    last_epoch = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        last_epoch = epoch

        # 1. Clear gradients left over from the previous epoch.
        optimizer.zero_grad()

        # 2. Full-batch forward pass on all 200 examples at once.
        logits, _ = model(inputs)

        # 3. Compute CrossEntropyLoss directly on the raw logits.
        loss = criterion(logits, targets)

        # 4. Backpropagation: compute gradients d(loss)/d(parameter).
        loss.backward()

        # 5. Update every trainable weight and bias using Adam.
        optimizer.step()

        # Measure loss and accuracy from this epoch's forward pass (without tracking gradients).
        loss_val = float(loss.item())
        with torch.no_grad():
            correct, acc = compute_accuracy(logits, targets)

        # Track consecutive epochs at 100% training accuracy for early stopping.
        if correct == total_examples:
            consecutive_perfect += 1
        else:
            consecutive_perfect = 0

        # Save the best model: prioritize higher accuracy, then lower loss on ties.
        if (acc > best_acc) or (acc == best_acc and loss_val < best_loss):
            best_acc = acc
            best_loss = loss_val
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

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

        if epoch % LOG_EVERY == 0:
            print(
                f"Epoch {epoch:4d}/{MAX_EPOCHS}: "
                f"loss={loss_val:.4f}, accuracy={acc * 100:6.2f}% ({correct}/{total_examples}), "
                f"consecutive_100%={consecutive_perfect}"
            )

        if consecutive_perfect >= EARLY_STOP_PATIENCE:
            stopped_early = True
            print(
                f"Early stopping at epoch {epoch}: reached 100.00% training accuracy "
                f"for {EARLY_STOP_PATIENCE} consecutive epochs."
            )
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - start_time

    # Save best-performing weights (stored as CPU tensors for portable loading).
    best_weights_path = OUTPUT_DIR / "best_model.pt"
    torch.save(best_state, best_weights_path)

    # Save full training history to CSV.
    csv_path = OUTPUT_DIR / "training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "loss", "accuracy", "correct", "total", "consecutive_perfect"],
        )
        writer.writeheader()
        writer.writerows(history)

    # Save separate loss and accuracy curves.
    loss_plot_path, acc_plot_path = save_plots(history)

    final_row = history[-1]
    print("\n=== Training Summary ===")
    print(f"Stopped early: {stopped_early} (ran {last_epoch} epochs)")
    print(
        f"Final epoch ({last_epoch}): "
        f"loss={final_row['loss']:.6f}, accuracy={float(final_row['accuracy']) * 100:.2f}% "
        f"({final_row['correct']}/{total_examples})"
    )
    print(
        f"Best checkpoint (epoch {best_epoch}): "
        f"loss={best_loss:.6f}, accuracy={best_acc * 100:.2f}%"
    )
    print(f"Total training time: {elapsed_sec:.4f} seconds")
    print("Note: All 200 examples were used during training. This measures training-set fit, NOT unseen generalization.")
    print(f"\nSaved initial weights: {initial_weights_path}")
    print(f"Saved best weights:    {best_weights_path}")
    print(f"Saved history CSV:     {csv_path}")
    print(f"Saved loss plot:       {loss_plot_path}")
    print(f"Saved accuracy plot:   {acc_plot_path}")


if __name__ == "__main__":
    main()

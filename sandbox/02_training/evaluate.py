"""Evaluate initial vs. trained AdditionColumnNet and analyze hidden activation changes."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dataset import build_dataset
from model import AdditionColumnNet

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
TOLERANCE = 1e-6


def select_device() -> torch.device:
    """Prefer CUDA GPU when available; otherwise fall back to CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Selected device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print("Selected device: cpu (CUDA unavailable; GPU name: None)")
    return device


def load_model(weights_path: Path, device: torch.device) -> AdditionColumnNet:
    """Instantiate AdditionColumnNet and load a saved state_dict onto device."""
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {weights_path}. Run train.py first."
        )
    model = AdditionColumnNet().to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def format_activations(activations: torch.Tensor) -> str:
    """Format 32 activations into 4 aligned rows of 8 numbers."""
    values = activations.detach().cpu().tolist()
    lines = []
    for start in range(0, len(values), 8):
        chunk = "  ".join(
            f"[{start + offset:02d}]={val:8.4f}"
            for offset, val in enumerate(values[start : start + 8])
        )
        lines.append(f"  {chunk}")
    return "\n".join(lines)


def analyze_activation_pair(
    before: torch.Tensor,
    after: torch.Tensor,
    tolerance: float = TOLERANCE,
) -> dict[str, int | float | torch.Tensor]:
    """Compare two 32-element ReLU activation vectors element by element."""
    before_cpu = before.detach().cpu()
    after_cpu = after.detach().cpu()
    abs_diff = torch.abs(after_cpu - before_cpu)

    changed_mask = abs_diff > tolerance
    num_changed = int(changed_mask.sum().item())
    total = abs_diff.numel()
    num_unchanged = total - num_changed
    pct_changed = (num_changed / total) * 100.0

    # With ReLU outputs (>= 0), classify each neuron as zero (<= tol) or positive (> tol).
    before_pos = before_cpu > tolerance
    after_pos = after_cpu > tolerance

    pos_to_pos = int((before_pos & after_pos).sum().item())
    pos_to_zero = int((before_pos & ~after_pos).sum().item())
    zero_to_pos = int((~before_pos & after_pos).sum().item())
    zero_to_zero = int((~before_pos & ~after_pos).sum().item())

    return {
        "abs_diff": abs_diff,
        "changed": num_changed,
        "unchanged": num_unchanged,
        "pct_changed": pct_changed,
        "pos_to_pos": pos_to_pos,
        "pos_to_zero": pos_to_zero,
        "zero_to_pos": zero_to_pos,
        "zero_to_zero": zero_to_zero,
        "mean_abs_diff": float(abs_diff.mean().item()),
    }


def print_transition_report(title: str, before: torch.Tensor, after: torch.Tensor) -> dict:
    """Print detailed stats comparing two 32-element activation vectors."""
    stats = analyze_activation_pair(before, after)
    print(f"\n{title}")
    print(f"  Changed (|diff| > {TOLERANCE}):   {stats['changed']} / 32 ({stats['pct_changed']:.2f}%)")
    print(f"  Unchanged (|diff| <= {TOLERANCE}): {stats['unchanged']} / 32")
    print(f"  Positive -> Positive: {stats['pos_to_pos']}")
    print(f"  Positive -> Zero:     {stats['pos_to_zero']}")
    print(f"  Zero     -> Positive: {stats['zero_to_pos']}")
    print(f"  Zero     -> Zero:     {stats['zero_to_zero']}")
    print(f"  Mean absolute diff:   {stats['mean_abs_diff']:.6f}")
    return stats


def save_comparison_plots(
    untrained_a: torch.Tensor,
    untrained_b: torch.Tensor,
    trained_a: torch.Tensor,
    trained_b: torch.Tensor,
) -> tuple[Path, Path]:
    """Create graphs comparing [8,4,0] vs [5,4,0] and untrained vs trained activations."""
    indices = list(range(32))
    width = 0.38

    ua = untrained_a.detach().cpu().tolist()
    ub = untrained_b.detach().cpu().tolist()
    ta = trained_a.detach().cpu().tolist()
    tb = trained_b.detach().cpu().tolist()

    # Graph 1: [8, 4, 0] vs [5, 4, 0] before and after training, plus absolute differences.
    input_diff_path = OUTPUT_DIR / "hidden_activation_comparison.png"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

    # Top-left: Untrained activations for both inputs.
    axes[0, 0].bar([i - width / 2 for i in indices], ua, width=width, label="[8, 4, 0]", color="#1f77b4")
    axes[0, 0].bar([i + width / 2 for i in indices], ub, width=width, label="[5, 4, 0]", color="#ff7f0e")
    axes[0, 0].set_title("Untrained: Hidden Activations ([8, 4, 0] vs [5, 4, 0])")
    axes[0, 0].set_ylabel("Activation Value")
    axes[0, 0].legend()
    axes[0, 0].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Top-right: Trained activations for both inputs.
    axes[0, 1].bar([i - width / 2 for i in indices], ta, width=width, label="[8, 4, 0]", color="#1f77b4")
    axes[0, 1].bar([i + width / 2 for i in indices], tb, width=width, label="[5, 4, 0]", color="#ff7f0e")
    axes[0, 1].set_title("Trained: Hidden Activations ([8, 4, 0] vs [5, 4, 0])")
    axes[0, 1].set_ylabel("Activation Value")
    axes[0, 1].legend()
    axes[0, 1].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Bottom-left: Absolute difference before training.
    diff_u = [abs(b - a) for a, b in zip(ua, ub)]
    axes[1, 0].bar(indices, diff_u, color="#9467bd")
    axes[1, 0].set_title("Untrained: |h([5, 4, 0]) - h([8, 4, 0])|")
    axes[1, 0].set_xlabel("Hidden Neuron Index")
    axes[1, 0].set_ylabel("Absolute Difference")
    axes[1, 0].set_xticks(range(0, 32, 2))
    axes[1, 0].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Bottom-right: Absolute difference after training.
    diff_t = [abs(b - a) for a, b in zip(ta, tb)]
    axes[1, 1].bar(indices, diff_t, color="#2ca02c")
    axes[1, 1].set_title("Trained: |h([5, 4, 0]) - h([8, 4, 0])|")
    axes[1, 1].set_xlabel("Hidden Neuron Index")
    axes[1, 1].set_ylabel("Absolute Difference")
    axes[1, 1].set_xticks(range(0, 32, 2))
    axes[1, 1].grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(input_diff_path, dpi=150)
    plt.close(fig)

    # Graph 2: Untrained vs Trained activations for the SAME input.
    learning_path = OUTPUT_DIR / "learning_effect_comparison.png"
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)

    axes[0].bar([i - width / 2 for i in indices], ua, width=width, label="Untrained", color="#7f7f7f")
    axes[0].bar([i + width / 2 for i in indices], ta, width=width, label="Trained", color="#2ca02c")
    axes[0].set_title("Effect of Learning on Same Input: [8, 4, 0]")
    axes[0].set_ylabel("Activation Value")
    axes[0].legend()
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    axes[1].bar([i - width / 2 for i in indices], ub, width=width, label="Untrained", color="#7f7f7f")
    axes[1].bar([i + width / 2 for i in indices], tb, width=width, label="Trained", color="#1f77b4")
    axes[1].set_title("Effect of Learning on Same Input: [5, 4, 0]")
    axes[1].set_xlabel("Hidden Neuron Index")
    axes[1].set_ylabel("Activation Value")
    axes[1].set_xticks(range(0, 32, 1))
    axes[1].legend()
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(learning_path, dpi=150)
    plt.close(fig)

    return input_diff_path, learning_path


def main() -> None:
    device = select_device()

    initial_model = load_model(OUTPUT_DIR / "initial_model.pt", device)
    trained_model = load_model(OUTPUT_DIR / "best_model.pt", device)

    inputs, targets = build_dataset()
    inputs = inputs.to(device)
    targets = targets.to(device)
    total_examples = targets.numel()

    with torch.no_grad():
        init_logits, _ = initial_model(inputs)
        init_preds = torch.argmax(init_logits, dim=1)
        init_correct = int((init_preds == targets).sum().item())
        init_incorrect = total_examples - init_correct
        init_acc = (init_correct / total_examples) * 100.0

        trained_logits, _ = trained_model(inputs)
        trained_preds = torch.argmax(trained_logits, dim=1)
        trained_correct = int((trained_preds == targets).sum().item())
        trained_incorrect = total_examples - trained_correct
        trained_acc = (trained_correct / total_examples) * 100.0

    print("\n=== Full 200-Combination Evaluation (Training Set) ===")
    print(f"Total examples:            {total_examples}")
    print(f"Before training - Correct:   {init_correct} / {total_examples} ({init_acc:.2f}%)")
    print(f"Before training - Incorrect: {init_incorrect} / {total_examples}")
    print(f"After training  - Correct:   {trained_correct} / {total_examples} ({trained_acc:.2f}%)")
    print(f"After training  - Incorrect: {trained_incorrect} / {total_examples}")
    print("Note: All 200 possible combinations were in the training set, so this measures training-set fit, NOT generalization to unseen examples.")

    print("\nIncorrect predictions AFTER training:")
    if trained_incorrect == 0:
        print("  None (0 incorrect predictions).")
    else:
        for i in range(total_examples):
            pred = int(trained_preds[i].item())
            true = int(targets[i].item())
            if pred != true:
                a, b, c = (int(v) for v in inputs[i].tolist())
                print(f"  Input [{a}, {b}, {c}] -> predicted={pred}, correct={true}")

    # Specific example comparison.
    specific_inputs = [
        [8, 4, 0],
        [5, 4, 0],
        [9, 9, 1],
        [0, 0, 0],
        [9, 9, 0],
        [8, 4, 1],
    ]

    print("\n=== Specific Input Comparison ===")
    print(
        f"{'Input':<14} {'Correct':>7} {'Untrained':>10} {'Trained':>8} {'Softmax Conf.':>14}"
    )
    print("-" * 57)

    with torch.no_grad():
        for vals in specific_inputs:
            x = torch.tensor([vals], dtype=torch.float32, device=device)
            u_logits, _ = initial_model(x)
            t_logits, _ = trained_model(x)

            # Softmax converts raw logits into probabilities that sum to 1 (used only for reporting).
            t_probs = torch.softmax(t_logits.squeeze(0), dim=0)
            u_pred = int(torch.argmax(u_logits.squeeze(0)).item())
            t_pred = int(torch.argmax(t_logits.squeeze(0)).item())
            confidence = float(t_probs[t_pred].item()) * 100.0
            correct_ans = sum(vals)

            print(
                f"{str(vals):<14} {correct_ans:>7} {u_pred:>10} {t_pred:>8} {confidence:>13.2f}%"
            )

    # Hidden activation analysis for [8, 4, 0] vs [5, 4, 0].
    x_orig = torch.tensor([[8.0, 4.0, 0.0]], dtype=torch.float32, device=device)
    x_mod = torch.tensor([[5.0, 4.0, 0.0]], dtype=torch.float32, device=device)

    with torch.no_grad():
        _, u_orig_h = initial_model(x_orig)
        _, u_mod_h = initial_model(x_mod)
        _, t_orig_h = trained_model(x_orig)
        _, t_mod_h = trained_model(x_mod)

    u_orig_h = u_orig_h.squeeze(0)
    u_mod_h = u_mod_h.squeeze(0)
    t_orig_h = t_orig_h.squeeze(0)
    t_mod_h = t_mod_h.squeeze(0)

    print("\n=== Hidden Activation Analysis: [8, 4, 0] vs [5, 4, 0] ===")
    print("\n--- BEFORE TRAINING (Untrained Model) ---")
    print("Hidden activations for [8, 4, 0]:")
    print(format_activations(u_orig_h))
    print("Hidden activations for [5, 4, 0]:")
    print(format_activations(u_mod_h))
    print_transition_report("Input-change statistics (Untrained: [8, 4, 0] -> [5, 4, 0]):", u_orig_h, u_mod_h)

    print("\n--- AFTER TRAINING (Trained Model) ---")
    print("Hidden activations for [8, 4, 0]:")
    print(format_activations(t_orig_h))
    print("Hidden activations for [5, 4, 0]:")
    print(format_activations(t_mod_h))
    print_transition_report("Input-change statistics (Trained: [8, 4, 0] -> [5, 4, 0]):", t_orig_h, t_mod_h)

    print("\n=== Learning Effect: Untrained vs Trained on the SAME Input ===")
    print_transition_report("Same input [8, 4, 0] (Untrained -> Trained):", u_orig_h, t_orig_h)
    print_transition_report("Same input [5, 4, 0] (Untrained -> Trained):", u_mod_h, t_mod_h)

    input_diff_path, learning_path = save_comparison_plots(
        u_orig_h, u_mod_h, t_orig_h, t_mod_h
    )
    print(f"\nSaved input-change comparison plot:    {input_diff_path}")
    print(f"Saved learning-effect comparison plot: {learning_path}")


if __name__ == "__main__":
    main()

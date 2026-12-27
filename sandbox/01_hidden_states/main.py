"""Run an untrained addition-column network on three inputs and inspect hidden activations."""

import torch

from model import AdditionColumnNet


def format_activations(activations: torch.Tensor) -> str:
    """Format a 1D tensor of 32 activations into 4 aligned rows of 8 numbers."""
    values = activations.tolist()
    lines = []
    for start in range(0, len(values), 8):
        chunk = "  ".join(f"[{start + offset:02d}]={val:8.4f}" for offset, val in enumerate(values[start : start + 8]))
        lines.append(f"  {chunk}")
    return "\n".join(lines)


def main() -> None:
    # Fix PyTorch's random number generator so initial weights are identical every run.
    torch.manual_seed(42)

    # Keep the experiment explicitly on CPU for simplicity and broad compatibility.
    device = torch.device("cpu")

    # Initialize the network with random untrained weights and biases.
    model = AdditionColumnNet().to(device)

    # Switch to evaluation mode (good practice whenever inspecting predictions).
    model.eval()

    print("=== Model Architecture ===")
    print(model)

    # Count every scalar weight and bias marked as trainable (requires_grad=True).
    total_trainable_params = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )
    print(f"\nTotal trainable parameters: {total_trainable_params}")

    # Define the three test examples: (label, [first_digit, second_digit, incoming_carry]).
    examples = [
        ("Original input", [8, 4, 0]),
        ("Modified input", [5, 4, 0]),
        ("Maximum total example", [9, 9, 1]),
    ]

    # Store hidden activations from the original and modified inputs for comparison.
    saved_hidden: dict[str, torch.Tensor] = {}

    print("\n=== Forward Passes (Untrained Model) ===")

    # torch.no_grad() disables gradient tracking because we are not training the model.
    with torch.no_grad():
        for label, values in examples:
            # nn.Linear expects floating-point tensors.
            # Adding an outer list gives shape (1, 3), meaning a batch of 1 example with 3 features.
            x = torch.tensor([values], dtype=torch.float32, device=device)

            # Run the forward pass: get 20 class logits and 32 hidden activations.
            logits, hidden = model(x)

            # Remove the batch dimension of size 1 so shapes become (20,) and (32,).
            logits_1d = logits.squeeze(0)
            hidden_1d = hidden.squeeze(0)

            # argmax returns the index (0..19) with the highest raw score (logit).
            predicted_class = int(torch.argmax(logits_1d).item())

            # Ground-truth mathematical column total: digit_a + digit_b + carry_in.
            correct_total = sum(values)

            # Save hidden activations for the original vs. modified comparison below.
            saved_hidden[label] = hidden_1d

            print(f"\n--- {label} ---")
            print(f"Input values (digit_a, digit_b, carry_in): {values}")
            print(f"Correct mathematical total: {correct_total}")
            print(f"Predicted class (untrained): {predicted_class}")
            print("Hidden activations (all 32 values):")
            print(format_activations(hidden_1d))

    # Compare the hidden activations for [8, 4, 0] vs. [5, 4, 0].
    hidden_before = saved_hidden["Original input"]
    hidden_after = saved_hidden["Modified input"]

    # Element-wise absolute difference: |after[i] - before[i]| for each hidden neuron i.
    abs_diff = torch.abs(hidden_after - hidden_before)

    # Use a small tolerance because floating-point arithmetic can introduce tiny rounding noise.
    tolerance = 1e-6
    changed_mask = abs_diff > tolerance
    num_changed = int(changed_mask.sum().item())
    total_units = hidden_before.numel()
    percent_changed = (num_changed / total_units) * 100.0

    print("\n=== Comparison: Original [8, 4, 0] vs. Modified [5, 4, 0] ===")
    print("\nHidden activations BEFORE modification ([8, 4, 0]):")
    print(format_activations(hidden_before))

    print("\nHidden activations AFTER modification ([5, 4, 0]):")
    print(format_activations(hidden_after))

    print("\nAbsolute difference |after - before|:")
    print(format_activations(abs_diff))

    print(f"\nTolerance: {tolerance}")
    print(f"Hidden activations changed: {num_changed} / {total_units}")
    print(f"Percentage of hidden activations changed: {percent_changed:.2f}%")


if __name__ == "__main__":
    main()

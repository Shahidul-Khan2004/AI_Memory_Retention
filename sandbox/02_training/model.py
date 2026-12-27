"""Minimal neural network reused from Experiment 01 (one column of decimal addition)."""

import torch
import torch.nn as nn


class AdditionColumnNet(nn.Module):
    """Feedforward network mapping (digit_a, digit_b, carry_in) to 20 column-sum classes (0..19)."""

    def __init__(self) -> None:
        # Always call super().__init__() first so PyTorch tracks layers and trainable parameters.
        super().__init__()

        # Hidden layer: 3 inputs -> 32 neurons.
        # Parameter count: (3 * 32 weights) + 32 biases = 128 parameters.
        self.hidden_layer = nn.Linear(in_features=3, out_features=32)

        # ReLU activation: replaces negative values with 0 and leaves positive values unchanged.
        self.relu = nn.ReLU()

        # Output layer: 32 hidden activations -> 20 raw class scores ("logits") for sums 0..19.
        # Parameter count: (32 * 20 weights) + 20 biases = 660 parameters.
        # Total trainable parameters: 128 + 660 = 788.
        self.output_layer = nn.Linear(in_features=32, out_features=20)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one forward pass and return both (logits, hidden_activations)."""
        # Shape: (batch_size, 3) -> (batch_size, 32).
        pre_activation = self.hidden_layer(x)

        # Apply ReLU to obtain the 32 hidden activations.
        hidden_activations = self.relu(pre_activation)

        # Shape: (batch_size, 32) -> (batch_size, 20).
        # Do NOT apply Softmax here because CrossEntropyLoss expects raw logits.
        logits = self.output_layer(hidden_activations)

        return logits, hidden_activations

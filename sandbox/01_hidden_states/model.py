"""Minimal neural network for inspecting hidden activations on one column of decimal addition."""

import torch
import torch.nn as nn


class AdditionColumnNet(nn.Module):
    """Feedforward network mapping (digit_a, digit_b, carry_in) to 20 column-sum classes (0..19)."""

    def __init__(self) -> None:
        # Always call super().__init__() first so PyTorch can track layers and parameters.
        super().__init__()

        # Hidden layer: transforms 3 input numbers into 32 learned weighted combinations + 32 biases.
        # Parameter count: (3 * 32 weights) + 32 biases = 128 parameters.
        self.hidden_layer = nn.Linear(in_features=3, out_features=32)

        # ReLU activation: sets negative numbers to 0 and keeps positive numbers unchanged.
        # Without a non-linear activation like ReLU, stacked Linear layers collapse into one Linear layer.
        self.relu = nn.ReLU()

        # Output layer: transforms the 32 hidden activations into 20 raw scores ("logits"),
        # one score for each possible column total from 0 to 19 (max is 9 + 9 + 1 = 19).
        # Parameter count: (32 * 20 weights) + 20 biases = 660 parameters.
        self.output_layer = nn.Linear(in_features=32, out_features=20)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one forward pass and return both (logits, hidden_activations)."""
        # Step 1: Compute weighted sums + biases for the 32 hidden neurons.
        # Input shape: (batch_size, 3) -> Output shape: (batch_size, 32).
        pre_activation = self.hidden_layer(x)

        # Step 2: Apply ReLU so negative values become 0.
        # These 32 numbers are the hidden activations we want to inspect.
        hidden_activations = self.relu(pre_activation)

        # Step 3: Compute the 20 class logits from the 32 hidden activations.
        # Shape: (batch_size, 32) -> (batch_size, 20).
        logits = self.output_layer(hidden_activations)

        # Returning both values lets us inspect the internal state alongside the prediction.
        return logits, hidden_activations

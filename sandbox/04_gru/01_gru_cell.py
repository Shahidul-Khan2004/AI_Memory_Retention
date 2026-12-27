"""Experiment 04A. Run one untrained GRU update on the digits 8 and 4."""

import torch
from torch import nn


def main():
    torch.manual_seed(42)
    cell = nn.GRUCell(input_size=2, hidden_size=4)
    x = torch.tensor([[8.0, 4.0]])  # One example, two digits.
    h_previous = torch.zeros(1, 4)  # One example, four hidden coordinates.
    h_new = cell(x, h_previous)

    print("PyTorch version:", torch.__version__)
    print("GRU cell:", cell)
    print("Input:", x)
    print("Previous hidden state:", h_previous)
    print("New hidden state:", h_new)
    print("\nTrainable parameters:")
    for name, parameter in cell.named_parameters():
        print(name, tuple(parameter.shape))

    total = sum(p.numel() for p in cell.parameters() if p.requires_grad)
    print("Total trainable parameters:", total)
    assert h_new.shape == (1, 4)
    assert torch.isfinite(h_new).all()
    assert total == 96
    print("GRU shape and parameter checks passed.")


if __name__ == "__main__":
    main()

"""Experiment 04A, part 3. Inspect two updates of one untrained CPU GRU cell."""
import torch
from torch import nn


def inspect_step(cell, x, h):
    # Each row is one example. .T puts the weight matrix into (in, out) order.
    from_x = x @ cell.weight_ih.T + cell.bias_ih
    from_h = h @ cell.weight_hh.T + cell.bias_hh

    # Split the feature axis into reset, update and candidate contributions.
    xr, xz, xn = from_x.chunk(3, dim=1)
    hr, hz, hn = from_h.chunk(3, dim=1)

    r = torch.sigmoid(xr + hr)
    z = torch.sigmoid(xz + hz)
    n = torch.tanh(xn + r * hn)
    h_new = z * h + (1 - z) * n
    return r, z, n, h_new


@torch.no_grad()
def main():
    torch.manual_seed(42)
    torch.set_printoptions(precision=6, sci_mode=False)
    cell = nn.GRUCell(input_size=2, hidden_size=4).eval()
    x = torch.tensor([[8.0, 4.0]])
    h = torch.zeros(1, 4)
    print("PyTorch", torch.__version__, "on CPU")
    print("Input held fixed across both steps:", x)

    for step in (1, 2):
        r, z, n, manual = inspect_step(cell, x, h)
        reference = cell(x, h)  # For verification only.
        print(f"\nStep {step}")
        print("Previous state  ", h)
        print("Reset gate      ", r)
        print("Update gate     ", z)
        print("Candidate       ", n)
        print("Manual result   ", manual)
        print("PyTorch result  ", reference)
        print(f"Maximum absolute difference: {(manual-reference).abs().max().item():.3g}")

        old = h[0, 0].item()
        keep = z[0, 0].item()
        candidate = n[0, 0].item()
        print(f"Channel 0: {keep:.6f} * ({old:.6f}) + "
              f"{1-keep:.6f} * ({candidate:.6f}) = {manual[0, 0].item():.6f}")

        torch.testing.assert_close(manual, reference, rtol=1e-5, atol=1e-6)
        h = manual  # This is the only input that changes on step 2.

    print("\nPASS: both manual updates agree with GRUCell within tolerance.")


if __name__ == "__main__":
    main()

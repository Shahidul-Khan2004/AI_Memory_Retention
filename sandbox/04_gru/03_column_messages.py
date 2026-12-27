"""Experiment 04A, part 4. Trace an edit through an untrained GRU on CPU.

Run with Python and PyTorch. No checkpoints, training or other project files required.
"""
import torch
from torch import nn
from torch.nn.functional import one_hot


def encode(a, b):
    # The units column is row 0. The other rows follow in increasing place value.
    if len(a) != len(b) or not a or not all(c in "0123456789" for c in a + b):
        raise ValueError("Supply two equally wide decimal strings, e.g. '128' and '244'.")
    pairs = [[int(x), int(y)] for x, y in zip(reversed(a), reversed(b))]
    # Two digits, each represented by ten numbers with a single 1.
    return one_hot(torch.tensor(pairs), num_classes=10).flatten(1).float()


def run_round(cell, digits, h, connected=True):
    # Every row reads from the SAME previous snapshot. There is no wraparound.
    message = torch.zeros_like(h)
    if connected:
        message[1:] = h[:-1]  # units -> tens, tens -> hundreds
    x = torch.cat([digits, message], dim=1)
    return cell(x, h)  # Each row also receives its own previous hidden state.


def trace(cell, a, b, connected=True):
    digits = encode(a, b)
    h = digits.new_zeros(len(a), cell.hidden_size)
    states = [h]  # Round zero, before any digits have been processed.
    for _ in range(len(a)):
        h = run_round(cell, digits, h, connected)
        states.append(h)
    return torch.stack(states)  # (rounds including zero, columns, hidden width)


def compare(cell, connected):
    original = trace(cell, "128", "244", connected)
    edited = trace(cell, "125", "244", connected)
    # Compare the same column and round in two separate executions.
    distance = torch.linalg.vector_norm(edited - original, dim=-1)
    print("\nMessages", "ON" if connected else "OFF")
    print("Round       Units        Tens    Hundreds")
    for t, row in enumerate(distance):
        print(f"{t:5d}" + "".join(f"{v:12.6f}" for v in row.tolist()))

    # Any change before the earliest possible round indicates a wiring error.
    assert torch.count_nonzero(distance[0]) == 0
    assert torch.count_nonzero(distance[1, 1:]) == 0
    assert distance[2, 2].item() == 0
    if not connected:
        assert torch.count_nonzero(distance[:, 1:]) == 0
    return distance


@torch.no_grad()
def main():
    torch.manual_seed(42)
    cell = nn.GRUCell(input_size=20 + 32, hidden_size=32).eval()
    print("PyTorch", torch.__version__, "on CPU")
    print("128 + 244 versus 125 + 244. Only the units digit of A changes.")
    print("Each entry is the distance between two 32-value hidden states.")
    on = compare(cell, connected=True)
    off = compare(cell, connected=False)
    torch.testing.assert_close(on[:, 0], off[:, 0])
    print("\nPASS: no change arrived early or crossed a disconnected link.")
    print("Both versions ran every row. This experiment measures propagation only.")


if __name__ == "__main__":
    main()

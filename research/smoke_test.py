"""Offline CPU checks of the actual upstream model, equations and gradients."""
import argparse
import time
from common import ROOT, metadata, save_json, setup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(ROOT / "research/results/smoke.json"))
    args = parser.parse_args()
    started = time.perf_counter()
    setup(11)
    import torch
    from torch_geometric.data import Data
    from src.models.lamp import LAMP
    from src.layers.convolutions.lamp_conv import normalized_adjacency

    # Irregular-degree path, unlike a regular graph where K can vanish.
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
    features = torch.randn(3, 4, 2)
    model = LAMP(input_dim=2, output_dim=1, hidden_dim=8, L=2,
                 xi=1.0, gamma=0.1, beta=0.1, epsilon=0.1)
    conv = model.conv
    checks = []
    damping = conv.mixing.dissipativity
    torch.testing.assert_close(damping(), torch.eye(8) * 0.1)
    torch.testing.assert_close(conv.S.linear.weight.T, -conv.S.linear.weight)
    torch.testing.assert_close(conv.K.linear.weight.T, conv.K.linear.weight)
    checks.append("initial Gamma and constrained channel matrices")

    matrices = {}
    for kind in ("sym", "antisym"):
        ei, ew = normalized_adjacency(edges, None, kind)
        # PyG messages flow source -> target: B[target, source].
        matrix = torch.zeros(4, 4)
        matrix.index_put_((ei[1], ei[0]), ew, accumulate=True)
        torch.testing.assert_close(matrix.T, matrix if kind == "sym" else -matrix)
        matrices[kind] = matrix
    assert matrices["antisym"].abs().sum() > 0
    checks.append("normalized symmetric/antisymmetric adjacency on irregular graph")

    h0 = torch.randn(4, 8)
    h_manual = (features[0] @ conv.U + h0) / conv.xi
    for _ in range(conv.L):
        flow = (h_manual @ (conv.W - conv.W.T - damping()).T
                + matrices["sym"] @ h_manual @ conv.S.linear.weight.T
                + conv.beta * matrices["antisym"] @ h_manual @ conv.K.linear.weight.T
                + conv.bias)
        h_manual = h_manual + conv.epsilon * torch.tanh(flow)
    torch.testing.assert_close(conv(features[0], h0, edges), h_manual)
    checks.append("dense reference agrees with upstream impulse and Euler message passing")

    x = features.clone().requires_grad_()
    h = None
    for t in range(3):
        y, h = model(Data(x=x[t], edge_index=edges), h)
    assert y.shape == (4, 1) and h.shape == (4, 8)
    assert torch.isfinite(y).all() and torch.isfinite(h).all()
    loss = (y - torch.tensor([[0.0], [1.0], [-1.0], [0.5]])).square().mean()
    loss.backward()
    gradient = damping.diagonal.grad.clone()
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert x.grad[0].abs().sum() > 0
    before = damping.diagonal.detach().clone()
    torch.optim.Adam(model.parameters(), lr=0.001).step()
    assert not torch.equal(before, damping.diagonal)
    checks.append("finite forward/backward; final loss reaches first input and learns Gamma")

    with torch.no_grad():
        _, carried = model(Data(x=features[-1], edge_index=edges), h.detach())
        _, reset = model(Data(x=features[-1], edge_index=edges), None)
        assert not torch.allclose(carried, reset)
        perm = torch.tensor([2, 0, 3, 1])
        inverse = torch.argsort(perm)
        y1, h1 = model(Data(x=features[0], edge_index=edges), h0)
        y2, h2 = model(Data(x=features[0][perm], edge_index=inverse[edges]), h0[perm])
        torch.testing.assert_close(y2, y1[perm])
        torch.testing.assert_close(h2, h1[perm])
    checks.append("state carry differs from reset; node permutation equivariance")

    for gamma in (0.0, 0.1):
        fixed = LAMP(input_dim=2, output_dim=1, hidden_dim=8, L=2,
                     dissipation="fixed", gamma=gamma)
        assert not fixed.conv.mixing.dissipativity.diagonal.requires_grad
        torch.testing.assert_close(fixed.conv.mixing.dissipativity(), torch.eye(8) * gamma)
    checks.append("fixed and zero dissipation supported without upstream edits")
    link = LAMP(input_dim=2, output_dim=1, hidden_dim=8, L=1, level="link")
    yl, _ = link(Data(x=features[0], edge_index=edges, link_pred_ids=edges), None)
    assert yl.shape == (3, 1)
    checks.append("link readout shape")

    result = {**metadata(), "status": "passed", "seed": 11,
              "classification": "synthetic smoke test, not benchmark reproduction",
              "settings": {"nodes": 4, "timesteps": 3, "input_dim": 2, "hidden_dim": 8, "L": 2},
              "checks": checks, "loss_before_single_update": loss.item(),
              "gamma_gradient_l2": gradient.norm().item(),
              "earliest_input_gradient_l2": x.grad[0].norm().item(),
              "elapsed_seconds": time.perf_counter() - started}
    save_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()

"""Read-only dataset/checkpoint checks plus explicitly supplemental cheap baselines."""
import argparse
import json
import time
from common import ROOT, UPSTREAM, metadata, save_json, setup, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "research/results/audit.json"))
    args = parser.parse_args()
    start = time.perf_counter()
    setup(11)
    import torch
    import yaml
    from src import training, utils
    from src.datasets.tasks.node_prediction import NodePredictionDataset
    ds = NodePredictionDataset(name="ChickenPox", val_split=0.1, test_split=0.1)
    raw_path = ROOT / "research/data/chickenpox.raw.json"
    raw = json.loads(raw_path.read_text())
    fx = torch.tensor(raw["FX"], dtype=torch.float32)
    snapshots = list(ds.train_data) + list(ds.val_data) + list(ds.test_data)
    for i, s in enumerate(snapshots):
        torch.testing.assert_close(s.x, fx[i:i+4].T, rtol=0, atol=0)
        torch.testing.assert_close(s.y, fx[i+4], rtol=0, atol=0)
    train_y = torch.stack([s.y for s in ds.train_data])
    baselines = {}
    for split in ("val", "test"):
        data = list(getattr(ds, f"{split}_data"))
        y = torch.stack([s.y for s in data])
        estimates = {"training_per_node_mean": train_y.mean(0).expand_as(y),
                     "last_input_persistence": torch.stack([s.x[:, -1] for s in data])}
        baselines[split] = {name: {"MSE": (p-y).square().mean().item(), "MAE": (p-y).abs().mean().item()}
                            for name, p in estimates.items()}
    run_dir = ROOT / "research/results/chickenpox_3epochs"
    run = json.loads((run_dir / "run_summary.json").read_text())
    model = training.build_model(run["configuration"], ds, torch.device("cpu"))
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    scores = training.evaluate(model, ds, "test", None, torch.nn.functional.mse_loss, ["MSE", "MAE"], torch.device("cpu"))
    expected = next(row for row in run["scores"] if row["Set"] == "Test")
    assert all(scores[k] == expected[k] for k in scores)

    # Diagnose the initial loss gradient separately from Adam's L2 penalty.
    # No optimizer step or changed evaluation methodology is involved.
    training.set_seed(11)
    initial = training.build_model(run["configuration"], ds, torch.device("cpu"))
    p, y = training.predict_snapshots(initial, list(ds.train_data)[:16], torch.device("cpu"))
    torch.nn.functional.mse_loss(p, y).backward()
    diagonal = initial.conv.mixing.dissipativity.diagonal
    task_grad_norm = diagonal.grad.norm().item()
    regularizer_norm = (run["configuration"]["Optimizer"]["weight_decay"] * diagonal.detach()).norm().item()
    grids = {str(p.relative_to(UPSTREAM)): len(utils.cartesian_product(yaml.safe_load(p.read_text())))
             for p in sorted((UPSTREAM / "configurations/hyperparameters").rglob("*.yaml"))}
    result = {**metadata(), "status": "passed", "classification": "supplemental baseline evaluation and read-only audit",
              "raw_data_sha256": sha256(raw_path), "raw_shape": list(fx.shape),
              "raw_matches_all_cached_snapshots_exactly": True,
              "raw_global_mean": fx.mean().item(), "raw_global_std": fx.std(unbiased=False).item(),
              "checkpoint_test_scores_exact_match": scores,
              "model_parameter_elements": sum(p.numel() for p in model.parameters()),
              "supplemental_baselines": baselines,
              "initial_first_batch_task_gamma_logit_gradient_l2": task_grad_norm,
              "initial_first_batch_weight_decay_gamma_logit_gradient_l2": regularizer_norm,
              "grid_sizes": grids, "elapsed_seconds": time.perf_counter()-start}
    save_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

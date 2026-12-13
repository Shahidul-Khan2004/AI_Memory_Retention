"""Bounded ChickenPox run using unchanged upstream fit and dataset split logic."""
import argparse
import copy
import time
from pathlib import Path
from common import ROOT, UPSTREAM, metadata, save_json, setup, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, default=ROOT / "research/results/chickenpox_3epochs")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 5:
        parser.error("This bounded research harness permits only 1-5 epochs.")
    if args.output.exists():
        parser.error("Use a new output directory to preserve earlier results.")
    started = time.perf_counter()
    setup(args.seed)
    import torch
    import yaml
    from src import training
    from src.datasets.tasks.node_prediction import NodePredictionDataset

    dataset_cfg = yaml.safe_load((UPSTREAM / "configurations/datasets/node_prediction/ChickenPox.yaml").read_text())
    table = yaml.safe_load((UPSTREAM / "paper/node_prediction.yaml").read_text())
    entry = table["entries"]["ChickenPox"]
    config = {"Model": copy.deepcopy(entry["Model"]), "Optimizer": copy.deepcopy(entry["Optimizer"]),
              "Override": {**entry["Override"], "epochs": args.epochs},
              "Validation": {"monitor": table["monitor"]}}
    data_started = time.perf_counter()
    dataset = NodePredictionDataset(**dataset_cfg)
    data_seconds = time.perf_counter() - data_started
    epochs = []
    original_train_epoch = training.train_epoch

    def instrumented_epoch(model, *pos, **kw):
        tic = time.perf_counter()
        loss = original_train_epoch(model, *pos, **kw)
        gamma = model.conv.mixing.dissipativity().diagonal().detach()
        epochs.append({"epoch": len(epochs) + 1, "train_batch_mean_loss": loss,
                       "training_seconds": time.perf_counter() - tic,
                       "gamma_min": gamma.min().item(), "gamma_max": gamma.max().item(),
                       "gamma_mean": gamma.mean().item()})
        print(epochs[-1], flush=True)
        return loss

    # Instrument timing only. The original function performs every update.
    training.train_epoch = instrumented_epoch
    fit_started = time.perf_counter()
    try:
        scores = training.fit(config, dataset_cfg["default"], dataset, args.seed,
                              str(args.output), torch.device("cpu"), deterministic=True)
    finally:
        training.train_epoch = original_train_epoch
    fit_seconds = time.perf_counter() - fit_started
    state = torch.load(args.output / "model.pt", weights_only=True)
    gamma = state["conv.mixing.dissipativity.diagonal"].sigmoid()
    counts = {split: len(getattr(dataset, f"{split}_data")) for split in ("train", "val", "test")}
    sample = dataset.train_data[0]
    data_dir = ROOT / "research/data/node_prediction/ChickenPox"
    result = {**metadata(), "status": "completed", "classification": "partial pipeline reproduction; shortened training",
              "configuration": config, "defaults": dataset_cfg["default"], "seed": args.seed,
              "epochs": epochs, "split_snapshots": counts,
              "nodes": sample.x.shape[0], "input_dim": dataset.input_dim,
              "edge_count": sample.edge_index.shape[1],
              "data_preparation_seconds": data_seconds, "fit_seconds": fit_seconds,
              "training_epochs_seconds": sum(e["training_seconds"] for e in epochs),
              "total_seconds": time.perf_counter() - started,
              "selected_checkpoint_gamma": gamma.tolist(),
              "scores": scores.to_dict(orient="records"),
              "data_sha256": {p.name: sha256(p) for p in sorted(data_dir.glob("*.pt"))}}
    save_json(args.output / "run_summary.json", result)
    print(scores.to_string(index=False), flush=True)
    print(f"Fit: {fit_seconds:.3f}s; peak RSS: {result['peak_rss_mib']:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()

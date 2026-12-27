"""Experiment 05A. Put next to 05_train_gru.py and pass the epoch-22 .pt path.
CUDA required by default. Pass --device cpu only for a deliberate CPU control.
Uses natural development data and hand-picked edits. No training or file writes.
Example: python 07_trace_edits_cuda.py runs/gru_.../best_model.pt
"""
import argparse
import json
import runpy
from pathlib import Path

import torch


def trace(model, x, device):
    # With all_rounds=True, digit_head receives [batch, round, column, channel].
    captured = []
    def observe(head, inputs):
        captured.append(inputs[0])

    hook = model.digit_head.register_forward_pre_hook(observe)
    try:
        logits, carries = model(x, all_rounds=True)
    finally:
        hook.remove()
    h, = captured
    # Validate actual tensors after a complete forward pass, before reporting success.
    if any(t.device != device for t in (x, h, logits, carries, *model.parameters())):
        raise RuntimeError(f"Mixed device placement. Expected {device}.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"Verified forward pass | model, inputs, hidden states and logits on {device}")
    if not torch.isfinite(h).all():
        raise ValueError("Non-finite hidden states")
    return h, logits, carries


def compare_rounds(model, batch, pairs, device):
    x, digits, carries = (t.to(device) for t in batch(pairs))
    h, logits, bits = trace(model, x, device)
    pred = logits.argmax(-1)
    overflow = bits[:, :, -1].argmax(-1)
    # Every answer is 16 predicted digits plus the predicted overflow bit.
    correct = (pred == digits[:, -1:]).all(-1) & (overflow == carries[:, -1:, -1])
    same_answer = (pred == pred[:, 4:5]).all(-1) & (overflow == overflow[:, 4:5])
    print(f"Natural dev, {len(pairs)} problems. Distances are Euclidean (L2).")
    print("Round   Correct   Answers differing from R5   Mean state distance from R5")
    for t in range(4, h.size(1)):
        delta = torch.linalg.vector_norm(h[:, t] - h[:, 4], dim=-1)
        print(f"{t+1:5d} {int(correct[:, t].sum()):9d} {int((~same_answer[:, t]).sum()):27d} {delta.mean().item():30.6f}")
    dist = torch.linalg.vector_norm(h[:, -1] - h[:, 4], dim=-1)
    print(f"R5 to R16, distances above 1e-6: {int((dist > 1e-6).sum())}/{dist.numel()}")
    print("Problems with any answer change after R5:", int((~same_answer[:, 5:]).any(-1).sum()))
    return int(correct[:, -1].sum())


def compare_edits(model, batch, device):
    pairs = [(128, 244), (127, 244), (125, 244)]
    x = batch(pairs)[0].to(device)
    h, scores, carries = trace(model, x, device)
    print("\nTrace shape including all three problems:", tuple(h.shape))
    digits = scores[:, -1].argmax(-1)
    bits = carries[:, -1].argmax(-1)
    for i, (a, b) in enumerate(pairs):
        answer = int(bits[i, -1]) * 10**x.size(1)
        answer += sum(v * 10**j for j, v in enumerate(digits[i].tolist()))
        print(f"{a} + {b} -> {answer}, expected {a+b}, predicted units carry {int(bits[i, 0])}")
    for i in (1, 2):
        # Same round and column across two fresh solves. Each distance compares 32 values.
        delta = torch.linalg.vector_norm(h[i] - h[0], dim=-1)
        print(f"\n128 -> {pairs[i][0]} | B fixed at 244")
        print("Round      Units       Tens   Hundreds  Thousands")
        for t in (0, 1, 2, 3, 4, 7, 15):
            print(f"{t+1:5d}", *(f"{v:10.6f}" for v in delta[t, :4].tolist()))
        # A units edit cannot reach column j before round j+1 (j starts at 0).
        if (torch.triu(delta, diagonal=1) > 1e-6).any():
            raise RuntimeError("An edit arrived earlier than expected.")
    print("All updates ran. The distance threshold only checks propagation.")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    path = args.checkpoint
    print(f"PyTorch {torch.__version__} | CUDA build {torch.version.cuda} | requested {args.device}")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable in this Python environment. Stopped before inference. "
                         "Check nvidia-smi and your active environment's PyTorch build.")
        device = torch.device("cuda:0")
        print("Using", device, torch.cuda.get_device_name(device))
        torch.set_float32_matmul_precision("highest")
    else:
        device = torch.device("cpu")
    if not path.is_file():
        parser.error(f"Checkpoint not found: {path}")
    source = runpy.run_path(str(Path(__file__).with_name("05_train_gru.py")))
    torch.set_num_threads(2)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    for k in ("width", "hidden", "data_seed"):
        if saved["config"][k] != source[k.upper()]:
            raise ValueError(f"Mismatch between checkpoint and 05_train_gru.py for {k}")
    model = source["ColumnSolver"]().eval()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.to(device)
    cfg = saved["config"]
    print(f"Checkpoint {path} | epoch {saved['epoch']} | seed {cfg['seed']} | trained on {cfg['device']}")
    if cfg["width"] != 16:
        parser.error("This experiment requires the 16-column baseline.")
    split = path.with_name("splits.json")
    if split.exists():
        pairs = json.loads(split.read_text(encoding="utf-8"))["natural_dev"]
    else:
        print("Regenerating natural dev from the original split generator.")
        pairs = source["make_splits"]()["natural_dev"]
    hits = compare_rounds(model, source["make_batch"], pairs, device)
    ref = saved["natural_dev"]
    print(f"Natural dev | current {hits}/{len(pairs)} | saved {ref['correct']}/{ref['count']}")
    if (hits, len(pairs)) != (ref["correct"], ref["count"]):
        print("WARNING: counts differ. Verify the split and compare with --device cpu.")
    compare_edits(model, source["make_batch"], device)


if __name__ == "__main__":
    main()

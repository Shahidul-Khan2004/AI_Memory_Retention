"""26B. Replay a saved Experiment 26 audit with the frozen B_local controller.

Save next to 26_controller_pilot.py. Example from GRU_Retraining:
    python 26b_batched_local.py gru_long_carry.pt runs/controller26_20270101T064310_106627Z --device cuda

No training or threshold selection. This is an implementation comparison on
the SAME edits. It does not estimate accuracy on a new sample. Runs are
read-only. Use only your own trusted scripts, weights and audit files.
"""
import argparse
import csv
import json
from pathlib import Path
import runpy
import statistics
import time

import torch


def grouped(p, model, data, place, net, threshold):
    """Same as 26's B_local rollout except that each round scores all its columns together."""
    x, old, _, edited = data
    n, width = edited.shape
    h = old[0]
    count = x.new_zeros((n,))
    for r in range(1, width + 1):
        # All five state features come from the cache or the previous round.
        # No within-round decisions feed B_local. Do not use this for C_pool.
        v = p["channels"](old, h, r)                    # [N,r,H,5]
        flag = edited[:, :r].float()
        s = torch.stack((flag, flag.new_full(flag.shape, r / width)), dim=-1)
        logits = net(v.reshape(n * r, -1, 5), s.reshape(n * r, 2))
        copy = logits.sigmoid().reshape(n, r) >= threshold
        # Gather only rows selected for actual GRU execution.
        batch, col = (~copy).nonzero(as_tuple=True)
        stage = old[r].clone()
        if batch.numel():
            inp = torch.cat((x[batch, col], p["shift"](h)[batch, col]), dim=-1)
            stage[batch, col] = model.cell(inp, h[batch, col])
        h = stage
        count = count + copy.float().sum(-1)
    return p["readout"](model, h, place), count.long()


def trace(fn, model, net, n, k, threshold, expected_calls):
    """Record scores and actual GRU dispatch outside the timed benchmark."""
    scores, rows = [], []

    def capture(module, inputs, output):
        scores.append(output.reshape(n, -1).sigmoid())

    controller_hook = net.register_forward_hook(capture)
    gru_hook = model.cell.register_forward_pre_hook(
        lambda module, inputs: rows.append(inputs[0].shape[0]))
    try:
        answer, copies = fn()
    finally:
        controller_hook.remove()
        gru_hook.remove()
    if len(scores) != expected_calls:
        raise RuntimeError(f"Observed {len(scores)} controller calls, expected {expected_calls}.")
    score = torch.cat(scores, dim=1)
    if score.shape != (n, k) or not torch.isfinite(score).all() or (answer < 0).any():
        raise RuntimeError("Unexpected trace shape or invalid model output.")
    mask = score >= threshold
    if not torch.equal(mask.sum(-1), copies) or sum(rows) != int((k - copies).sum().item()):
        raise RuntimeError("Inconsistent copy masks or actual GRU row counts.")
    return score, mask, answer, k - copies, rows


def verify_csv(folder, name, edits, pred, counts, truth, fresh):
    with (folder / "audit.csv").open(newline="") as f:
        saved = sorted((v for v in csv.DictReader(f) if v["method"] == name),
                       key=lambda v: int(v["edit_id"]))
    if len(saved) != len(edits):
        raise RuntimeError(f"Unexpected {name} audit length. Check the run folder.")
    for i, v in enumerate(saved):
        fields = ("edit_id", "prediction", "gru_rows", "truth", "fresh")
        if (v["group"] != edits[i][0] or tuple(int(v[k]) for k in fields)
                != (i, pred[i], counts[i], truth[i], fresh[i])):
            raise RuntimeError(f"{name} differs from the saved run at edit {i}. "
                               "Check weights, edits, device, PyTorch version and precision.")


def benchmark(p, methods, device, repeats):
    names = list(methods)
    samples = {name: [] for name in names}
    for i in range(5 + repeats):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            p["sync"](device)
            start = time.perf_counter_ns()
            methods[name]()
            p["sync"](device)
            ms = (time.perf_counter_ns() - start) / 1e6
            if i >= 5:
                samples[name].append(ms)
    return {k: statistics.median(v) for k, v in samples.items()}


def run(args):
    p = runpy.run_path(str(Path(__file__).with_name("26_controller_pilot.py")))
    folder = args.run_dir
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. No automatic CPU fallback.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    hw = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"26B | {hw} | torch {torch.__version__} | same frozen pilot")
    report = json.loads((folder / "report.json").read_text())
    thresholds = json.loads((folder / "frozen_thresholds.json").read_text())
    edits = json.loads((folder / "edits.json").read_text())["audit"]
    state = torch.load(folder / "B_local.pt", map_location="cpu", weights_only=True)
    n, k, w = len(edits), p["K"], p["W"]
    th, delta = thresholds["B_local"], thresholds["delta"]
    if (state["kind"] != "B_local" or state["seed"] != report["seed"]
            or state["solver_sha256"] != p["SHA"] or report["checkpoint"] != p["SHA"]
            or n != report["sizes"]["audit"] or state["threshold"] != th
            or any(thresholds[key] != report["methods"][key]["chosen"]
                   for key in ("B_local", "delta"))):
        raise RuntimeError("Inconsistent solver, controller or saved run metadata.")
    if th is None or delta is None:
        raise RuntimeError("This comparison needs active B_local and delta policies.")
    model = p["load_solver"](args.checkpoint, device)
    net = p["Controller"]("B_local")
    net.load_state_dict(state["model"], strict=True)
    net = net.to(device).eval().requires_grad_(False)
    place = 10 ** torch.arange(w, device=device, dtype=torch.long)
    data, truth, fresh = p["prepare"](model, edits, place)
    truth, fresh = truth.tolist(), fresh.tolist()
    methods = {
        "fresh": lambda: p["execute"](model, data, place, "fresh"),
        "exact": lambda: p["execute"](model, data, place, "exact"),
        "delta": lambda: p["execute"](model, data, place, "delta", None, delta),
        "B_local": lambda: p["execute"](model, data, place, "B_local", net, th),
        "grouped": lambda: grouped(p, model, data, place, net, th),
    }
    stats = {}
    for name in ("fresh", "exact", "delta"):
        pred, counts, calls = p["audited"](model, data, place, name, None,
                                           delta if name == "delta" else None)
        verify_csv(folder, name, edits, pred, counts, truth, fresh)
        stats[name] = (sum(a == b for a, b in zip(pred, truth)), sum(counts), calls, 0)
    a = trace(methods["B_local"], model, net, n, k, th, k)
    b = trace(methods["grouped"], model, net, n, k, th, w)
    verify_csv(folder, "B_local", edits, a[2].tolist(), a[3].tolist(), truth, fresh)
    changed = [int((a[j] != b[j]).sum().item()) for j in (1, 2, 3)]
    print(f"Original audit reproduced | {n} edits | threshold {th} | delta {delta}")
    print(f"Changed masks {changed[0]}/{n*k} | answers {changed[1]}/{n} | "
          f"row counts {changed[2]}/{n} | max score difference {(a[0]-b[0]).abs().max().item():.3g}")
    if any(changed) or a[4] != b[4]:
        if changed[0]:
            i, site = (a[1] != b[1]).nonzero()[0].tolist()
            r = next(t for t in range(1, w+1) if site < t*(t+1)//2)
            print(f"Example disagreement at edit {i}, round {r}, column {site-r*(r-1)//2}.")
        raise RuntimeError("Execution changed. Stopping before timing.")
    for name, result, ncalls in (("B_local", a, k), ("grouped", b, w)):
        correct = sum(x == y for x, y in zip(result[2].tolist(), truth))
        stats[name] = (correct, sum(result[4]), len(result[4]), ncalls)
    print(f"PASS | {args.repeats} repeats | median ms per batch including routing, "
          "excluding input encoding, cache build, checks and I/O")
    ms = benchmark(p, methods, device, args.repeats)
    print("method        correct   rows/edit   GRU calls   controller calls   batch ms")
    for name, (ok, rows, gru, calls) in stats.items():
        print(f"{name:10} {ok:5}/{n:<4} {rows/n:10.2f} {gru:11} {calls:18} {ms[name]:10.3f}")
    print(f"B_local / grouped time = {ms['B_local']/ms['grouped']:.2f}x")
    print(f"Grouped / delta time = {ms['grouped']/ms['delta']:.2f}x  "
          f"Grouped / fresh time = {ms['grouped']/ms['fresh']:.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with torch.no_grad():
        run(args)

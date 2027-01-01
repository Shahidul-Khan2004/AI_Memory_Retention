"""26C2. How much of C_pool can run together without changing the policy?

Run next to 26_controller_pilot.py, 26b_batched_local.py and 26c_batch_scaling.py:
    python 26c2_group_features.py gru_long_carry.pt runs/controller26_20270101T064310_106627Z --device cuda

Uses all five saved controllers on the same 192 edits. No training, tuning,
new samples or changes to existing files. Times include the routing code.
+pool: group only the C_pool encoder and reductions.
+partial: also group the eight context features known at the start of each round.
The two current-round count features are evaluated in the original order.
"""
import argparse
import csv
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import runpy
import statistics

import torch


def encode_round(p, net, v):
    # v: [batch, candidate columns, hidden channels, 5 paired measurements]
    if net.kind == "C_pool":
        z = net.phi(v)   # [batch, columns, channels, 8]
        # Pool over hidden channels ONLY. Never pool across columns or edits.
        return torch.cat((z.mean(dim=2), z.amax(dim=2)), dim=-1)
    if net.kind == "A_raw":
        return v.flatten(2)
    if net.kind in ("B_summary", "B_linear"):
        return p["summarize"](v)
    raise ValueError("Use 26B's existing fully grouped schedule for B_local.")


def known_context(cached, edited, last, r, positions):
    """Vectorized version of the first eight entries of 26's context()."""
    digit, gap = cached
    n, w = edited.shape
    offset = positions[None, :] - positions[:r, None]
    reachable = (offset >= 0) & (offset <= w - r)
    higher = reachable & (offset > 0)
    length = higher.float().sum(-1)
    matches = (digit[:, :r, None] == digit[:, None, :]) & higher
    agree = matches.float().sum(-1) / length.clamp_min(1)
    # A probability gap is at most 1. Each window contains the current column.
    minimum = torch.where(reachable, gap[:, None, :], 2.0).amin(-1)
    left = torch.cat((last.new_zeros((n, 1)), last[:, :r-1]), dim=1)
    return torch.stack((edited[:, :r].float(), last.new_full((n, r), r / w),
                        (length / (w-1))[None, :].expand(n, r), gap[:, :r],
                        minimum, agree, last[:, :r], left), dim=-1)


def grouped_features(p, model, place, net, threshold, mode, data):
    x, old, cached, edited = data
    n, w = edited.shape
    h = old[0]
    last = x.new_zeros((n, w))
    count = x.new_zeros((n,))
    positions = torch.arange(w, device=x.device) if mode == "partial" else None
    for r in range(1, w+1):
        z = encode_round(p, net, p["channels"](old, h, r))
        now = torch.zeros_like(last)
        if mode == "partial":
            # Compute everything except overlap and prior before the decision loop.
            fixed = torch.cat((z, known_context(cached, edited, last, r, positions)), dim=-1)
        for j in range(r):
            if mode == "pool":
                cues = p["context"](cached, edited, r, j, last, now, count)
                features = torch.cat((z[:, j], cues), dim=-1)
            else:
                start = max(0, j-(w-r))
                overlap = now[:, start:j].sum(-1) / w
                prior = (count + now[:, :j].sum(-1)) / max(1, r*(r-1)//2+j)
                features = torch.cat((fixed[:, j], overlap[:, None], prior[:, None]), dim=-1)
            score = net.head(features).squeeze(-1).sigmoid()
            now[:, j] = (score >= threshold).float()
        # Same true sparse dispatch as 26. Only recomputed rows cross the GRU.
        bi, col = (now[:, :r] == 0).nonzero(as_tuple=True)
        stage = old[r].clone()
        if bi.numel():
            inp = torch.cat((x[bi, col], p["shift"](h)[bi, col]), dim=-1)
            stage[bi, col] = model.cell(inp, h[bi, col])
        h, last, count = stage, now, count + now.sum(-1)
    return p["readout"](model, h, place), count.long()


def trace(b, p, model, net, th, fn, data, schedule):
    """Verify actual encoder and head calls independently of GRU dispatch."""
    n, k = len(data[0]), p["K"]
    calls = p["W"] if schedule == "grouped" else k
    phi_sizes, hook = [], None
    if net.kind == "C_pool":
        hook = net.phi.register_forward_pre_hook(
            lambda mod, ins: phi_sizes.append(ins[0].numel() // 5))
    try:
        result = b["trace"](partial(fn, data), model, net.head, n, k, th, calls)
    finally:
        if hook is not None:
            hook.remove()
    if net.kind == "C_pool":
        expected = k if schedule == "serial" else p["W"]
        if len(phi_sizes) != expected or sum(phi_sizes) != n*k*p["H"]:
            raise RuntimeError("Inconsistent C_pool encoder dispatch.")
    return result, len(phi_sizes), calls


def run(args):
    root = Path(__file__).resolve().parent
    p, b, c = [runpy.run_path(str(root / name)) for name in (
        "26_controller_pilot.py", "26b_batched_local.py", "26c_batch_scaling.py")]
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. No automatic CPU fallback.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    hw = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    report, cuts, edits, nets = c["load_run"](args.run_dir, p, device)
    plan = c["policies"](cuts)
    original = c["read_original"](args.run_dir, edits, plan)
    model = p["load_solver"](args.checkpoint, device)
    place = 10 ** torch.arange(p["W"], device=device, dtype=torch.long)
    data, truth, fresh = p["prepare"](model, edits, place)
    n = len(edits)
    truth, fresh = truth.tolist(), fresh.tolist()
    print(f"26C2 | {hw} | torch {torch.__version__} | {n} original edits | seed {report['seed']}")
    print(f"Frozen cutoffs {cuts}. None = exact fallback. @fixed is diagnostic at 0.90.")
    funcs, refs, stats = {}, {}, []
    for spec in plan:
        base, kind, th, schedule, role = spec
        variants = [schedule]
        if kind == "C_pool":
            variants.extend(["pool", "partial"])
        elif kind in ("A_raw", "B_summary", "B_linear"):
            variants.append("partial")
        for mode in variants:
            name = base if mode == schedule else base + "+" + mode
            if mode == schedule:
                fn = partial(c["invoke"], p, b, model, place, nets, spec)
            else:
                fn = partial(grouped_features, p, model, place, nets[kind], th, mode)
            flipped, maxdiff, consistent = 0, 0.0, True
            if kind in nets:
                result, enc_calls, head_calls = trace(b, p, model, nets[kind], th, fn, data, mode)
                scores, masks, answers, costs, dispatch = result
                pred, rows, gru_calls = answers.tolist(), costs.tolist(), len(dispatch)
                refname = "B_local" if base == "B_local_serial" else base
                if mode == schedule and base != "B_local_serial":
                    refs[base] = result
                ref = refs[refname]
                flipped = int((masks != ref[1]).sum().item())
                maxdiff = float((scores - ref[0]).abs().max().item())
                consistent = (flipped == 0 and dispatch == ref[4] and
                              torch.equal(answers, ref[2]) and torch.equal(costs, ref[3]))
            else:
                pred, rows, gru_calls, head_calls, _ = c["observe"](
                    p, b, model, place, nets, spec, data)
                enc_calls = 0
                refname = base
            if mode == schedule and (not consistent or (pred, rows) != original[refname]):
                raise RuntimeError(f"{name} could not reproduce the original audit. "
                                   "Check the run, checkpoint, device and versions.")
            if consistent:
                funcs[name] = fn
            else:
                print(f"EXCLUDED {name}: {flipped} changed decisions. No timing comparison.")
            metrics = p["metrics"](pred, rows, truth, fresh)
            stats.append(dict(method=name, role=role, threshold=th, schedule=mode,
                              correct=metrics["correct"], harm=metrics["harm"],
                              rows_per_edit=metrics["rows_per_edit"], gru_calls=gru_calls,
                              phi_calls=enc_calls, head_calls=head_calls,
                              changed_decisions=flipped, max_score_diff=maxdiff,
                              equivalent=consistent))
    print(f"Reference reproduced. Checked {n*p['K']:,} decisions for each learned variant.")
    print("Timing with inputs and cache ready. Routing included. No hooks during timing.", flush=True)
    samples = c["time_calls"](p, funcs, [data], device, args.repeats, 3)
    med = {k: statistics.median(v) for k, v in samples.items()}
    print("Method                     ok   rows/edit phi head flips   median ms   base/new")
    for row in stats:
        name = row["method"]
        row["median_ms"] = med.get(name, "")
        row["mean_ms"] = statistics.mean(samples[name]) if name in med else ""
        row["base_over_new"] = med[name.split("+")[0]] / med[name] if name in med else ""
        timing = f"{med[name]:10.3f} {row['base_over_new']:9.2f}x" if name in med else "  EXCLUDED"
        print(f"{name:25} {row['correct']:3} {row['rows_per_edit']:10.2f} "
              f"{row['phi_calls']:3} {row['head_calls']:4} {row['changed_decisions']:5}  {timing}")
    print("base/new > 1 means faster than that same policy before its + change.")
    print("Null selected policies use the exact baseline. @fixed actually runs the network.")
    folder = args.output_root / datetime.now(timezone.utc).strftime("group26c2_%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "results.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    with (folder / "timings.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "repeat", "batch_ms"])
        for key, values in samples.items():
            writer.writerows((key, i, ms) for i, ms in enumerate(values))
    print("Saved", folder / "results.csv", "and timings.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repeats", type=int, default=17)
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with torch.no_grad():
        run(args)

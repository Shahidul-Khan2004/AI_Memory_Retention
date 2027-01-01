"""27A | Does more expensive recurrent work pay for routing?

Place beside 26, 26b, 26c, 26c2 and 26d. Pass the checkpoint, original 26
directory and completed 26D directory. No training or threshold selection.
Uses the first four 26D batches by default. These are repeated timing inputs.

The internal GRU gets replicated channels, following the idea of Net2WiderNet
(Chen et al., ICLR 2016, sec. 2.3, https://arxiv.org/abs/1511.05641).
We apply the rule separately to all three gates. The cache, incoming message
and controller still see 32 channels. This isolates a change in recurrent
workload, including replication costs. It cannot test generalization to a
separately trained wide model. A different accumulation order can alter
floating-point values. Audit decisions and answers before interpreting times.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from functools import partial
from itertools import islice
import json
import math
from pathlib import Path
import runpy
from statistics import median
import torch


def widen_weights(src, dst, copies):
    """Preserve the reset, update and candidate blocks in PyTorch order."""
    h, inputs = src.hidden_size, src.input_size
    d = h * copies
    if dst.hidden_size != d or dst.input_size != inputs:
        raise ValueError("Incompatible cell dimensions")
    for name in ("bias_ih", "bias_hh"):
        values = getattr(src, name).reshape(3, h).repeat(1, copies)
        getattr(dst, name).reshape(3, d)[:] = values
    wi = src.weight_ih.reshape(3, h, inputs)
    wh = src.weight_hh.reshape(3, h, h)
    dst.weight_ih.reshape(3, d, inputs)[:] = wi.repeat(1, copies, 1)
    # Each original hidden value now appears m times, so each contribution
    # must have 1/m of the old coefficient. The 52 input values are unchanged.
    dst.weight_hh.reshape(3, d, d)[:] = wh.repeat(1, copies, copies) / copies


class WiderCell(torch.nn.Module):
    def __init__(self, src, width):
        super().__init__()
        self.h = src.hidden_size
        self.m = width // self.h
        if self.m < 1 or self.h * self.m != width:
            raise ValueError("Internal width must be a multiple of the original width")
        self.core = torch.nn.GRUCell(src.input_size, width).to(
            device=src.weight_ih.device, dtype=src.weight_ih.dtype)
        self.core.requires_grad_(False)
        widen_weights(src, self.core, self.m)
        self.eval()

    def forward(self, x, h):
        expanded = self.core(x, h.repeat(1, self.m))
        # In exact arithmetic all m output blocks agree. Keep one for the
        # original external interface. This copy is inside the timed path.
        return expanded[:, :self.h].contiguous()


def read_json(path):
    return json.loads(path.read_text())


def load_frozen(args, p, c, d, device):
    pilot, folder = args.pilot, args.audit
    rep, cuts, _, nets = c["load_run"](pilot, p, device)
    cfg = read_json(folder / "settings.json")
    hashes = [(pilot / "edits.json", cfg["pilot_edits"]),
              (folder / "edits.json", cfg["audit_edits"]),
              (folder / "C_prev.pt", cfg["C_prev"])]
    hashes += [(pilot / (k + ".pt"), cfg["controllers"][k]) for k in c["NETWORKS"]]
    for path, expected in hashes:
        if c["digest"](path) != expected:
            raise ValueError(f"File differs from the 26D manifest: {path}")
    state = torch.load(folder / "C_prev.pt", map_location="cpu", weights_only=True)
    cuts["C_prev"] = state["threshold"]
    if (cfg["solver"] != p["SHA"] or state["solver_sha256"] != p["SHA"] or
            state["kind"] != "C_prev" or state["seed"] != rep["seed"] or
            cfg["original_seed"] != rep["seed"] or cfg["cuts"] != cuts or
            read_json(folder / "frozen_thresholds.json") != cuts or
            cfg["batch"] != d["BATCH"] or cfg["n"] != d["N"]):
        raise ValueError("The 26 and 26D files do not describe the same frozen run.")
    net = p["Controller"]("C_pool")
    net.load_state_dict(state["model"], strict=True)
    nets["C_prev"] = net.to(device).eval().requires_grad_(False)
    edits = read_json(folder / "edits.json")
    n = args.batches * cfg["batch"]
    if len(edits) != cfg["n"] or n > len(edits):
        raise ValueError("Requested sample does not fit the saved edit list.")
    with (folder / "audit.csv").open(newline="") as f:
        records = list(islice(csv.DictReader(f), n))
    if len(records) != n:
        raise ValueError("Incomplete 26D audit.csv")
    for i, rec in enumerate(records):
        group, old, new = edits[i]
        if (int(rec["edit_id"]), rec["group"], int(rec["old_truth"]), int(rec["truth"])) != (
                i, group, sum(old), sum(new)):
            raise ValueError(f"26D audit and edit list disagree at index {i}.")
    return cuts, nets, edits[:n], records, cfg


def delta_masks(p, model, place, data, threshold, expected):
    """Reconstruct deterministic masks outside timing and verify against 26."""
    x, old, _, edited = data
    h, masks = old[0], []
    for r in range(1, p["W"] + 1):
        a, b, c, d, _ = p["channels"](old, h, r).unbind(-1)
        change = torch.maximum(p["rms"](a-b), p["rms"](c-d))
        copy = (change <= threshold) & ~edited[:, :r]
        masks.append(copy)
        bi, col = (~copy).nonzero(as_tuple=True)
        next_h = old[r].clone()
        if bi.numel():
            inp = torch.cat((x[bi, col], p["shift"](h)[bi, col]), dim=-1)
            next_h[bi, col] = model.cell(inp, h[bi, col])
        h = next_h
    mask = torch.cat(masks, dim=1)
    actual = p["readout"](model, h, place).tolist(), (p["K"]-mask.sum(-1)).tolist()
    if actual != expected:
        raise RuntimeError("Delta mask reconstruction disagrees with the original rollout.")
    return mask


def audit_method(key, fn, spec, p, b, d, model, place, chunks, cuts):
    """Forward hooks measure actual execution here. Timing uses clean functions."""
    net, heads = spec
    answers, rows, masks = [], [], []
    for data in chunks:
        if net is None:
            a, r = d["measure"](fn, model, data, p["K"], key == "fresh")
            if key == "delta":
                masks.append(delta_masks(p, model, place, data, cuts[key], (a, r)))
        else:
            th = float(key.split("@")[1]) if "@" in key else cuts[key]
            _, mask, ans, counts, _ = b["trace"](
                partial(fn, data), model, net.head, len(data[0]), p["K"], th, heads)
            a, r = ans.tolist(), counts.tolist()
            masks.append(mask)
        answers.extend(a)
        rows.extend(r)
    return answers, rows, torch.cat(masks, dim=0) if masks else None


def policy_macs(net, candidates, channels):
    """Count dense matrix multiply-accumulates (MACs) for one edit.

    Each learned policy evaluates every candidate, even on a grouped call.
    A pooling encoder scores every visible channel at each candidate.
    We omit bias, activations, feature construction and all memory operations.
    """
    if net is None:
        return 0
    def weights(module):
        return sum(w.numel() for w in module.parameters() if w.ndim == 2)
    encoder = channels * weights(net.phi) if hasattr(net, "phi") else 0
    return candidates * (weights(net.head) + encoder)


def different(a, b):
    if len(a) != len(b):
        raise RuntimeError("Mismatched sample sizes")
    return sum(u != v for u, v in zip(a, b))


def csv_out(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    here = Path(__file__).resolve().parent
    names = ("26_controller_pilot", "26b_batched_local", "26c_batch_scaling",
             "26c2_group_features", "26d_unseen_reuse")
    p, b, c, g, d = [runpy.run_path(str(here / (n + ".py"))) for n in names]
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. For CPU checks use --device cpu explicitly.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    hw = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    model = p["load_solver"](args.checkpoint, device)
    base = model.cell
    cuts, nets, edits, records, cfg = load_frozen(args, p, c, d, device)
    place = 10 ** torch.arange(p["W"], device=device, dtype=torch.long)
    funcs, specs, aliases = d["methods"](p, b, g, model, place, nets, cuts)
    batch = cfg["batch"]
    truth = [sum(new) for _, _, new in edits]
    folder = args.output_root / datetime.now(timezone.utc).strftime("cost27a_%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    results, timings, baseline, lines = [], [], {}, []
    def log(msg):
        print(msg, flush=True)
        lines.append(msg)
        (folder / "summary.txt").write_text("\n".join(lines)+"\n")
    log(f"27A | {hw} | torch {torch.__version__} | {folder}")
    log(f"Frozen 26D | {len(edits)} reused edits {dict(Counter(e[0] for e in edits))} | batch {batch}")
    log(f"Selected {cuts}. Exact fallbacks: {list(aliases)}. @ rows are diagnostics.")
    log("Replicated GRU, 32 visible channels. Median ms per batch include routing and replication.")
    log("Preparation, original solve, cache build, hooks and I/O excluded. DRIFT means behavior changed.")
    d["write_json"](folder / "settings.json", dict(
        source_26d=cfg, versions={k:c["digest"](here/(k+".py")) for k in (*names, Path(__file__).stem)},
        device=hw, torch=str(torch.__version__), widths=args.widths, batches=args.batches,
        repeats=args.repeats, warmup=args.warmup, batch=batch, audit_folder=args.audit.name))
    original_old = [int(r["old_pred"]) for r in records]
    try:
        for width in args.widths:
            model.cell = base if width == base.hidden_size else WiderCell(base, width)
            chunks, old = [], []
            for start in range(0, len(edits), batch):
                data, answers = d["make_cache"](p, model, edits[start:start+batch], place)
                chunks.append(data)
                old.extend(answers)
            old_diff = different(old, original_old)
            checked = {}
            for key, fn in funcs.items():
                checked[key] = audit_method(key, fn, specs[key], p, b, d, model, place, chunks, cuts)
                if width == base.hidden_size:
                    ans, rows, _ = checked[key]
                    if (old_diff or ans != [int(r[key]) for r in records] or
                            rows != [int(r[key+"_rows"]) for r in records]):
                        raise RuntimeError(f"Width 32 failed to reproduce 26D for {key}. "
                                           "Check hardware, PyTorch and saved run files.")
                    baseline[key] = checked[key]
            if width == base.hidden_size:
                log("PASS | width 32 reproduces 26D per-edit answers and row counts on the timed subset.")
            a_fresh = checked["fresh"][0]
            mismatch = different(a_fresh, checked["exact"][0])
            log(f"\nWidth {width} | old answer changes {old_diff} | fresh/exact mismatches {mismatch}")
            samples = c["time_calls"](p, funcs, chunks, device, args.repeats, args.warmup)
            med = {k:median(v) for k,v in samples.items()}
            log("method            correct harm   rows  ms/batch  vsFresh  vsDelta  flips status")
            for key in [*funcs, *aliases]:
                path = aliases.get(key, key)
                ans, rows, mask = checked[path]
                ref, refrows, refmask = baseline[path]
                flips = int((mask != refmask).sum().item()) if mask is not None else 0
                changed, count_diff = different(ans, ref), different(rows, refrows)
                m = p["metrics"](ans, rows, truth, a_fresh)
                status = "DRIFT" if (old_diff or mismatch or flips or changed or count_diff or
                                     different(a_fresh, baseline["fresh"][0])) else "matched"
                role = "fallback=exact" if key in aliases else "diagnostic" if "@" in key else "primary"
                s = samples[path]
                gru_macs = 3*width*(width+base.input_size)*m["rows_per_edit"]
                policy = policy_macs(specs[path][0], p["K"], base.hidden_size)
                r = dict(width=width, method=key, role=role, **m, flips=flips,
                         changed_answers=changed, changed_row_counts=count_diff, old_changes=old_diff,
                         exact_disagreements=mismatch, status=status, median_ms=med[path],
                         p95_ms=sorted(s)[math.ceil(.95*len(s))-1], samples=len(s),
                         speedup_vs_fresh=med["fresh"]/med[path], speedup_vs_delta=med["delta"]/med[path],
                         gru_matmul_macs_per_edit=gru_macs, controller_matmul_macs_per_edit=policy,
                         combined_matmul_macs_per_edit=gru_macs+policy)
                results.append(r)
                if key in aliases:
                    continue
                timings.extend(dict(width=width,method=key,repeat=i,batch_id=i%len(chunks),ms=ms)
                               for i,ms in enumerate(s))
                log(f"{key:17} {m['correct']:5} {m['harm']:4} {m['rows_per_edit']:6.2f} "
                    f"{med[path]:9.3f} {r['speedup_vs_fresh']:8.3f} {r['speedup_vs_delta']:8.3f} "
                    f"{flips:6} {status}")
            table = {r["method"]:r for r in results if r["width"] == width}
            col = "combined_matmul_macs_per_edit"
            gap = table["delta"][col] - table["B_local"][col]
            log(f"GRU + controller matrix MACs per edit saved by B_local vs delta: {gap:+,.1f}")
            csv_out(folder/"results.csv", results)
            csv_out(folder/"timings.csv", timings)
    finally:
        model.cell = base
    log("Ratios above 1 mean faster than that baseline. Compare only matched rows on both sides.")
    log("MACs cover GRU and controller matrices only. Timing includes feature calculations. No extra training or transfer.")
    print("Share", folder/"summary.txt", "and", folder/"results.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "pilot", "audit"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--widths", type=int, nargs="+", default=[32,64,128,256,512,1024])
    ap.add_argument("--repeats", type=int, default=16, help="Rounded up to complete batch passes")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--output-root", type=Path, default=Path("runs"))
    args = ap.parse_args()
    if (args.widths[0] != 32 or any(w < 32 or w % 32 for w in args.widths)
            or len(set(args.widths)) != len(args.widths)):
        ap.error("Give distinct positive multiples of 32 starting with 32.")
    if min(args.batches, args.repeats) < 1 or args.warmup < 0:
        ap.error("Batches and repeats must be positive and warmup nonnegative.")
    with torch.no_grad():
        run(args)


if __name__ == "__main__":
    main()

"""27B | What does it cost to choose the rows?

Put next to the 26, 26b, 26c, 26c2, 26d and 27 scripts. Run on the same
machine with the same two experiment directories as 27A. No training.

1. Recheck all original methods and their own answers, including errors.
2. Compare B_local and delta with a common routing loop. On each live path,
   decisions are made from information available before running the GRU.
3. In diagnostic controls, replay each method's OWN decisions and indices
   recorded outside timing. Retain the GRU, lookup, cache copies and readout.
   The feature control computes B_local's inputs but uses recorded decisions.
4. Compare two live B_local implementations, one reusing four RMS reductions.
   Reject a change in any decision, row count or answer. Report both timing
   statistics and paired differences for the same batches.

Recorded paths are counterfactual timing controls, never deployment results.
The intervention estimates differences in elapsed time, including interaction
with scheduling. It is not a measurement of isolated GPU kernel durations.
"""
import argparse
import csv
import json
from datetime import datetime, timezone
from functools import partial
import math
from pathlib import Path
import runpy
from statistics import mean, median

import torch
import torch.nn.functional as F


def reuse_rms(v, rms):
    """Same nine features as summarize() in 26, with 7 RMS calls instead of 11."""
    a, b, c, d, e = v.unbind(-1)
    na, nb, nc, nd = rms(a), rms(b), rms(c), rms(d)
    return torch.stack((
        rms(a-b) / (na+nb+1e-6), rms(c-d) / (nc+nd+1e-6),
        F.cosine_similarity(a, b, dim=-1, eps=1e-6),
        F.cosine_similarity(c, d, dim=-1, eps=1e-6),
        na, nb, nc, nd, rms(e)), dim=-1)


def recorded(mask, w):
    """Split a flat triangular mask into GPU-resident round masks and indices."""
    masks, indices = [], []
    start = 0
    for r in range(1, w+1):
        item = mask[:, start:start+r].contiguous()
        masks.append(item)
        indices.append((~item).nonzero(as_tuple=True))
        start += r
    if start != mask.shape[1]:
        raise ValueError("Unexpected triangular layout")
    return masks, indices


def local_inputs(p, v, edited, r, fast):
    n, w = edited.shape
    flag = edited[:, :r].float()
    extra = torch.stack((flag, flag.new_full(flag.shape, r / w)), dim=-1)
    flat = v.reshape(n*r, -1, 5)
    z = reuse_rms(flat, p["rms"]) if fast else p["summarize"](flat)
    return torch.cat((z, extra.reshape(n*r, 2)), dim=1)


def controlled(p, model, place, net, cuts, policy, mode, item, capture=None):
    """Use the same gather, scatter and counting operations on both routes."""
    data, saved = item
    x, old, _, edited = data
    n, w = edited.shape
    h = old[0]
    count = x.new_zeros((n,))
    masks, indices = saved[policy] if mode in ("mask", "index", "features") else (None, None)
    for r in range(1, w+1):
        if mode in ("mask", "index"):
            copy = masks[r-1]
        else:
            v = p["channels"](old, h, r)
            if policy == "delta":
                a, b, c, d, _ = v.unbind(-1)
                change = torch.maximum(p["rms"](a-b), p["rms"](c-d))
                copy = (change <= cuts["delta"]) & ~edited[:, :r]
            else:
                # Eager mode also executes this in the features-only control.
                features = local_inputs(p, v, edited, r, mode == "reuse_rms")
                if mode == "features":
                    copy = masks[r-1]
                else:
                    score = net.head(features).sigmoid().reshape(n, r)
                    copy = score >= cuts["B_local"]
                del features
        if capture is not None:
            capture.append(copy)
        # The last control also bypasses online nonzero and consumes its saved indices.
        batch, col = indices[r-1] if mode == "index" else (~copy).nonzero(as_tuple=True)
        stage = old[r].clone()
        if batch.numel():
            inp = torch.cat((x[batch, col], p["shift"](h)[batch, col]), dim=-1)
            stage[batch, col] = model.cell(inp, h[batch, col])
        h = stage
        count = count + copy.float().sum(-1)
    return p["readout"](model, h, place), count.long()


def prior_pairs(folder, cfg, log):
    """Read 27A's local raw timings. Compare methods from the same batch and pass."""
    settings = json.loads((folder/"settings.json").read_text())
    if settings["source_26d"] != cfg or settings["batch"] != cfg["batch"]:
        raise ValueError("Previous 27A data do not match this 26D source.")
    with (folder/"results.csv").open(newline="") as f:
        expected = {(int(x["width"]),x["method"]):x for x in csv.DictReader(f)}
    values = {}
    with (folder/"timings.csv").open(newline="") as f:
        for x in csv.DictReader(f):
            k = (int(x["width"]), x["method"])
            j, batch, ms = int(x["repeat"]), int(x["batch_id"]), float(x["ms"])
            times = values.setdefault(k, {})
            if batch != j % settings["batches"] or j in times or not math.isfinite(ms) or ms <= 0:
                raise ValueError("Inconsistent 27A timing records.")
            times[j] = ms
    for k, rec in expected.items():
        if rec["role"] == "fallback=exact":
            continue
        v = values[k]
        if sorted(v) != list(range(int(rec["samples"]))) or median(v.values()) != float(rec["median_ms"]):
            raise ValueError(f"Prior median or repeat count differs for {k}.")
    log(f"Previous 27A timings | {folder.name} | {settings['batches']} distinct batches")
    for width in settings["widths"]:
        local = values[width,"B_local"]
        for other in ("fresh", "delta"):
            control = values[width,other]
            if local.keys() != control.keys():
                raise ValueError("Incomplete paired timing series.")
            diff = [local[i]-control[i] for i in local]
            log(f"27A width {width} B_local vs {other} | faster {sum(v<0 for v in diff)}/{len(diff)} "
                f"| median paired B_local minus {other} {median(diff):+.4f} ms")


def paired(samples):
    """Decompose using paired differences BEFORE taking averages."""
    out = []
    for i in range(len(samples["fresh"])):
        def gap(suffix):
            return samples["B_local"+suffix][i] - samples["delta"+suffix][i]
        original = gap("")
        common = gap(".live")
        masks = gap(".mask")
        indices = gap(".index")
        row = dict(
            original_gap=original,
            schedule_residual=original-common,
            common_gap=common,
            extra_decision=common-masks,
            mask_gap=masks,
            index_build_difference=masks-indices,
            indexed_gap=indices,
            local_decision=samples["B_local.live"][i]-samples["B_local.mask"][i],
            rule_decision=samples["delta.live"][i]-samples["delta.mask"][i],
            local_features=samples["B_local.features"][i]-samples["B_local.mask"][i],
            local_head_and_cut=samples["B_local.live"][i]-samples["B_local.features"][i],
            rms_gain=samples["B_local.live"][i]-samples["B_local.reuse_rms"][i],
            improved_vs_delta=samples["B_local.reuse_rms"][i]-samples["delta.live"][i],
            improved_vs_original_delta=samples["B_local.reuse_rms"][i]-samples["delta"][i])
        if not math.isclose(row["extra_decision"], row["local_decision"]-row["rule_decision"],
                            abs_tol=1e-8):
            raise RuntimeError("Paired decision accounting mismatch")
        out.append(row)
    return out


def run(args):
    here = Path(__file__).resolve().parent
    scripts = ("26_controller_pilot", "26b_batched_local", "26c_batch_scaling",
               "26c2_group_features", "26d_unseen_reuse", "27_solver_cost")
    p, b, c, g, d, a = [runpy.run_path(str(here/(f+".py"))) for f in scripts]
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu explicitly for a CPU check.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    hw = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    model = p["load_solver"](args.checkpoint, device)
    cuts, nets, edits, records, cfg = a["load_frozen"](args, p, c, d, device)
    if args.width != p["H"]:
        model.cell = a["WiderCell"](model.cell, args.width)
    place = 10**torch.arange(p["W"], device=device, dtype=torch.long)
    funcs, specs, aliases = d["methods"](p, b, g, model, place, nets, cuts)
    batch = cfg["batch"]
    folder = args.output_root / datetime.now(timezone.utc).strftime("decision27b_%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    lines = []
    def log(msg):
        print(msg, flush=True)
        lines.append(msg)
        (folder/"summary.txt").write_text("\n".join(lines)+"\n")
    log(f"27B | {hw} | torch {torch.__version__} | {folder}")
    log(f"Width {args.width}, 32 visible channels | {len(edits)} saved edits | "
        f"{args.batches} batches of {batch} x {args.passes} passes")
    log(f"Frozen {cuts}. Exact fallback: {list(aliases)}. @ entries are diagnostics.")
    if args.previous is not None:
        prior_pairs(args.previous, cfg, log)
    d["write_json"](folder/"settings.json", dict(
        previous=args.previous.name if args.previous is not None else None, source=cfg, width=args.width, batches=args.batches, batch_size=batch, hw=hw,
        torch=str(torch.__version__), passes=args.passes, warmup=args.warmup, cuts=cuts,
        scripts={f:c["digest"](here/(f+".py")) for f in (*scripts, Path(__file__).stem)}))
    truth = [sum(e[2]) for e in edits]
    chunks = []
    for start in range(0, len(edits), batch):
        data, old = d["make_cache"](p, model, edits[start:start+batch], place)
        if old != [int(x["old_pred"]) for x in records[start:start+batch]]:
            raise RuntimeError("Old answer differs from 26D. Check width, device and checkpoint.")
        chunks.append(data)
    cases = [(data, {}) for data in chunks]
    timed, roles, base_key, checked = {}, {}, {}, {}
    for name, fn in funcs.items():
        pred, rows, mask = a["audit_method"](name, fn, specs[name], p, b, d, model, place, chunks, cuts)
        if pred != [int(x[name]) for x in records] or rows != [int(x[name+"_rows"]) for x in records]:
            raise RuntimeError(f"{name}: per-edit answers or rows drifted from 26D. Inspect before timing.")
        checked[name] = pred, rows
        if name in ("B_local", "delta"):
            for i, (_, saved) in enumerate(cases):
                saved[name] = recorded(mask[i*batch:(i+1)*batch], p["W"])
        timed[name] = lambda item, f=fn: f(item[0])
        roles[name] = "diagnostic cutoff" if "@" in name else "original"
        base_key[name] = name
    if checked["exact"][0] != checked["fresh"][0]:
        raise RuntimeError("Fresh and exact disagree.")
    log("PASS | all original paths reproduced each edit's 26D answer and GRU row count.")
    for key in ("B_local", "delta"):
        modes = ["live","mask","index"]
        if key == "B_local":
            modes.extend(("features", "reuse_rms"))
        for mode in modes:
            name = key+"."+mode
            fn = partial(controlled, p, model, place, nets["B_local"], cuts, key, mode)
            expected, counts = checked[key]
            for i, item in enumerate(cases):
                seen = []
                # d.measure expects data[0] to be a tensor. The wrapper keeps saved
                # masks outside its argument and checks actual GRU rows via hooks.
                def audit(data, saved=item[1]):
                    return fn((data, saved), capture=seen)
                pred, rows = d["measure"](audit, model, item[0], p["K"])
                sl = slice(i*batch, (i+1)*batch)
                reference = item[1][key][0]
                if (len(seen) != len(reference) or not torch.equal(torch.cat(seen, 1),
                        torch.cat(reference, 1)) or pred != expected[sl] or rows != counts[sl]):
                    raise RuntimeError(f"{name}: change in masks, answers or rows at batch {i}.")
            timed[name] = fn
            roles[name] = "live" if mode in ("live","reuse_rms") else "offline control"
            base_key[name] = key
    log(f"PASS | every control matched its policy on {len(edits)*p['K']:,} decisions, "
        "answers and row counts. The RMS optimization is live.")
    samples = c["time_calls"](p, timed, cases, device, args.passes*args.batches, args.warmup)
    def export(name, data):
        a["csv_out"](folder/name, data)
    export("timings.csv", [dict(method=k, role=roles[k], repeat=i, batch_id=i%args.batches,
            pass_index=i//args.batches, ms=t) for k, ts in samples.items() for i,t in enumerate(ts)])
    results = []
    log("Synchronized ms per batch. Cache construction, input encoding, recording and checks excluded.")
    log("method                 median     mean      p95    harm   rows/edit   role")
    for key in [*samples, *aliases]:
        path = aliases.get(key,key)
        ts = samples[path]
        pred, rows = checked[base_key[path]]
        stats = p["metrics"](pred, rows, truth, checked["fresh"][0])
        role = "fallback=exact" if key in aliases else roles[key]
        tail = sorted(ts)[math.ceil(.95*len(ts))-1]
        results.append(dict(method=key, role=role, median_ms=median(ts), mean_ms=mean(ts),
                            p95_ms=tail, samples=len(ts), **stats))
        log(f"{key:22} {median(ts):7.3f} {mean(ts):8.3f} {tail:8.3f} "
            f"{stats['harm']:7d} {stats['rows_per_edit']:10.3f}   {role}")
    export("results.csv", results)
    pairs = paired(samples)
    export("paired.csv", [dict(repeat=i,batch_id=i%args.batches,pass_index=i//args.batches,**v)
                          for i,v in enumerate(pairs)])
    log("\nPaired ms per batch. Gaps = B_local minus delta. Positive rms_gain means faster.")
    log("term                            mean    median   positive/total")
    for name in pairs[0]:
        ds = [pair[name] for pair in pairs]
        log(f"{name:29} {mean(ds):+8.3f} {median(ds):+9.3f}   {sum(t>0 for t in ds)}/{len(ds)}")
    log("Mean original_gap = schedule_residual + extra_decision + mask_gap.")
    log("Mean mask_gap = index_build_difference + indexed_gap. Medians need not add.")
    log("extra_decision compares live vs saved masks for BOTH policies using common routing.")
    log("The offline controls require decisions made earlier. Only live paths can claim speed.")
    log("These are timing contrasts with scheduling effects, not isolated kernel times.")
    print("Share",folder/"summary.txt","and",folder/"paired.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "pilot", "audit"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--previous", type=Path, help="Also check raw paired times in this 27A directory.")
    ap.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    ap.add_argument("--width", type=int, choices=(32,512,1024), default=1024)
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--output-root", type=Path, default=Path("runs"))
    args = ap.parse_args()
    if min(args.batches, args.passes) < 1 or args.warmup < 0:
        ap.error("Use positive batches and passes and nonnegative warmup.")
    with torch.no_grad():
        run(args)


if __name__ == "__main__":
    main()

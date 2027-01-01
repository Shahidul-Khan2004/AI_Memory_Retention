"""Experiment 26C | Does the controller ranking change with GPU batch size?

Save alongside 26_controller_pilot.py and 26b_batched_local.py. From that directory:
    python 26c_batch_scaling.py gru_long_carry.pt runs/controller26_20270101T064310_106627Z --device cuda

All five frozen networks run at the pilot's common 0.90 diagnostic threshold.
Development-selected policies are reported separately when different. A null
selection is the exact path. We assign it exact's measurement and never credit
the network for that result. B_local uses 26B grouping. Its original serial
schedule is measured too. Other controllers use their original history inputs.

This is a performance experiment. Keep the same 192 edited problems and their
cached inputs. For small batches use complete passes over that set. For larger
batches tile it on the GPU. Repeats never inflate the reported unique sample size.
No training, threshold tuning, target task or reserved test data. No runs overwritten.
"""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import runpy
import statistics
import time

import torch


DEFAULT = (1, 8, 32, 64, 192, 384, 768, 1536)
NETWORKS = ("A_raw", "B_local", "B_summary", "B_linear", "C_pool")


def batches(n, size):
    """Each size uses all n edits equally often. No padded tail batches."""
    if size <= 0 or (n % size and size % n):
        raise ValueError(f"Batch {size} must divide {n} or be a multiple of {n}.")
    return [[j % n for j in range(i, i + size)] for i in range(0, n, size)]


def pack(data, ids):
    x, old, cached, edited = data
    ix = torch.tensor(ids, dtype=torch.long, device=x.device)
    def gather(z):
        return z.index_select(0, ix)
    return gather(x), [gather(z) for z in old], tuple(map(gather, cached)), gather(edited)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(folder, p, device):
    report = json.loads((folder / "report.json").read_text())
    cuts = json.loads((folder / "frozen_thresholds.json").read_text())
    edits = json.loads((folder / "edits.json").read_text())["audit"]
    if (report["checkpoint"] != p["SHA"] or len(edits) != report["sizes"]["audit"]
            or len(edits) != 192 or set(p["MODELS"]) != set(NETWORKS)
            or Counter(row[0] for row in edits) != Counter({g: 64 for g in p["KINDS"]})):
        raise ValueError("Use the original balanced 192-edit pilot and its matching solver.")
    if len({tuple(row[2]) for row in edits}) != len(edits):
        raise ValueError("The original audit contains repeated modified problems.")
    for key in ("delta", *NETWORKS):
        if cuts[key] != report["methods"][key]["chosen"]:
            raise ValueError(f"Threshold mismatch for {key}. Use the original run folder.")
    if cuts["delta"] is None or cuts["B_local"] is None:
        raise ValueError("This experiment requires active delta and B_local in the saved run.")
    nets = {}
    for kind in NETWORKS:
        state = torch.load(folder / (kind + ".pt"), map_location="cpu", weights_only=True)
        if (state["kind"] != kind or state["seed"] != report["seed"] or
                state["threshold"] != cuts[kind] or state["solver_sha256"] != p["SHA"]):
            raise ValueError(f"Checkpoint metadata mismatch for {kind}.")
        net = p["Controller"](kind)
        net.load_state_dict(state["model"], strict=True)
        nets[kind] = net.to(device).eval().requires_grad_(False)
    return report, cuts, edits, nets


def policies(cuts):
    # name, architecture, threshold, schedule, label for interpreting the row
    plan = [("fresh", "fresh", None, "dense", "baseline"),
            ("exact", "exact", None, "triangular", "baseline"),
            ("delta", "delta", cuts["delta"], "rule", "selected")]
    for kind in NETWORKS:
        th = cuts[kind]
        schedule = "grouped" if kind == "B_local" else "serial"
        if th is not None:
            label = "selected+fixed" if th == .9 else "selected"
            plan.append((kind, kind, th, schedule, label))
        if th != .9:
            plan.append((kind + "@fixed", kind, .9, schedule, "diagnostic"))
        if kind == "B_local":
            plan.append(("B_local_serial", kind, th, "serial", "schedule control"))
    return plan


def invoke(p, b, model, place, nets, spec, data):
    _, kind, th, schedule, _ = spec
    if schedule == "grouped":
        return b["grouped"](p, model, data, place, nets[kind], th)
    return p["execute"](model, data, place, kind, nets.get(kind), th)


def observe(p, b, model, place, nets, spec, data):
    """Hook checks run once for EVERY batch, outside timing."""
    name, kind, th, schedule, _ = spec
    n = len(data[0])
    if kind not in nets:
        pred, rows, calls = p["audited"](model, data, place, kind, None, th)
        return pred, rows, calls, 0, None
    expected = p["W"] if schedule == "grouped" else p["K"]
    fn = partial(invoke, p, b, model, place, nets, spec, data)
    _, mask, ans, rows, dispatch = b["trace"](fn, model, nets[kind], n, p["K"], th, expected)
    return ans.tolist(), rows.tolist(), len(dispatch), expected, mask


def audit(p, b, model, place, nets, plan, chunks, indices, refs, edits, original,
          drift_writer, set_reference=False):
    """Compare with the 192-edit file and, for learned gates, its reference masks."""
    size, n = len(indices[0]), len(edits)
    results = {}
    full = {}
    for spec in plan:
        name, kind, th, schedule, role = spec
        if len(indices) > 32:
            print(f"  Auditing {name} on {len(indices)} small batches...", flush=True)
        ps, rs, gc, cc, masks = [], [], [], [], []
        for data in chunks:
            pred, rows, calls, controller_calls, mask = observe(
                p, b, model, place, nets, spec, data)
            ps.extend(pred)
            rs.extend(rows)
            gc.append(calls)
            cc.append(controller_calls)
            if mask is not None:
                masks.append(mask)
        # In each pass every edit appears the same number of times.
        ids = [j for group in indices for j in group]
        if ids != list(range(n)) * (len(ids) // n) or len(ps) != len(ids):
            raise RuntimeError("Unbalanced edit pass.")
        base = "B_local" if name == "B_local_serial" else name
        old = original[base]
        if set_reference and (ps != old[0] or rs != old[1]):
            raise RuntimeError(f"{name} differs from the original 192-edit CSV. "
                               "Check the GPU, pilot scripts and saved checkpoints.")
        flips = [0] * len(ids)
        if masks:
            mask = torch.cat(masks, dim=0)
            if set_reference:
                if name == "B_local_serial" and not torch.equal(mask, refs["B_local"]):
                    raise RuntimeError("26B serial and grouped masks disagree at B=192.")
                refs[name] = mask
            repeat_ix = torch.tensor(ids, dtype=torch.long, device=place.device)
            flips = (mask != refs[name].index_select(0, repeat_ix)).sum(-1).tolist()
        answer_changes = row_changes = 0
        for pos, i in enumerate(ids):
            new_answer, new_count = ps[pos] != old[0][i], rs[pos] != old[1][i]
            answer_changes += new_answer
            row_changes += new_count
            if new_answer or new_count or flips[pos]:
                drift_writer.writerow([size, name, i, pos // n, edits[i][0], old[0][i],
                                       ps[pos], old[1][i], rs[pos], flips[pos] if masks else ""])
        full[name] = ps
        truth = [sum(edits[i][2]) for i in ids]
        metrics = p["metrics"](ps, rs, truth, full["fresh"])
        results[name] = dict(method=name, role=role, schedule=schedule, threshold=th,
            batch=size, unique_edits=n, correct_unique=sum(ps[i] == truth[i] for i in range(n)),
            evaluated_slots=metrics["n"], correct_slots=metrics["correct"],
            harm_slots=metrics["harm"], rescue_slots=metrics["rescue"],
            rows_per_edit=metrics["rows_per_edit"], gru_calls_per_batch=statistics.mean(gc),
            controller_calls_per_batch=statistics.mean(cc), changed_answers=answer_changes,
            changed_row_counts=row_changes, changed_decisions=sum(flips) if masks else None)
        if name == "exact" and ps != full["fresh"]:
            raise RuntimeError(f"Exact and fresh answers disagree at batch {size}.")
    return results


def time_calls(p, funcs, chunks, device, requested, warmup):
    """Time synchronized, complete passes. Rotate the method order after each batch."""
    names = list(funcs)
    samples = {name: [] for name in names}
    n = len(chunks)
    passes = (requested + n - 1) // n
    for i in range(-warmup, passes * n):
        if passes * n > 40 and i >= 0 and i % 32 == 0:
            print(f"  Timing batch {i + 1}/{passes*n} for each method...", flush=True)
        data = chunks[i % n]
        start = i % len(names)
        for name in names[start:] + names[:start]:
            fn = funcs[name]
            p["sync"](device)
            t0 = time.perf_counter_ns()
            fn(data)
            p["sync"](device)
            elapsed = (time.perf_counter_ns() - t0) / 1.e6
            if i >= 0:
                samples[name].append(elapsed)
    return samples


def add_times(results, samples, cuts):
    mean = {k: statistics.mean(ts) for k, ts in samples.items()}
    for name, row in results.items():
        times, size = samples[name], row["batch"]
        row.update(timed_batches=len(times), median_batch_ms=statistics.median(times),
                   mean_batch_ms=mean[name], us_per_edit=1000 * mean[name] / size,
                   edits_per_second=1000 * size / mean[name],
                   time_over_delta=mean[name] / mean["delta"],
                   time_over_fresh=mean[name] / mean["fresh"])
    # No artificial timing noise when the selected policy just calls exact().
    for kind in NETWORKS:
        if cuts[kind] is None:
            results[kind] = dict(results["exact"], method=kind,
                                 role="fallback = exact", schedule="exact alias")


def read_original(folder, edits, plan):
    with (folder / "audit.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    expected = {}
    for name, *_ in plan:
        if name == "B_local_serial":
            continue
        rows = sorted((v for v in records if v["method"] == name), key=lambda v: int(v["edit_id"]))
        if len(rows) != len(edits):
            raise ValueError(f"Missing original audit for {name}.")
        for i, v in enumerate(rows):
            if (int(v["edit_id"]) != i or v["group"] != edits[i][0]
                    or int(v["truth"]) != sum(edits[i][2])):
                raise ValueError(f"Incorrect edit order or truth for {name}, row {i}.")
        expected[name] = ([int(v["prediction"]) for v in rows], [int(v["gru_rows"]) for v in rows])
    return expected


def run(args):
    root = Path(__file__).resolve().parent
    p = runpy.run_path(str(root / "26_controller_pilot.py"))
    b = runpy.run_path(str(root / "26b_batched_local.py"))
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. There is no automatic CPU fallback.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    hw = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    report, cuts, edits, nets = load_run(args.run_dir, p, device)
    n = len(edits)
    plan = policies(cuts)
    original = read_original(args.run_dir, edits, plan)
    sizes = list(dict.fromkeys(args.sizes))
    grids = {s: batches(n, s) for s in sizes}
    model = p["load_solver"](args.checkpoint, device)
    place = 10 ** torch.arange(p["W"], device=device, dtype=torch.long)
    data, truth, fresh = p["prepare"](model, edits, place)
    if fresh.tolist() != original["fresh"][0]:
        raise RuntimeError("Fresh run could not reproduce the saved 192-edit run.")
    folder = args.output_root / datetime.now(timezone.utc).strftime("batch26c_%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    print("Writing", folder, flush=True)
    funcs = {spec[0]: partial(invoke, p, b, model, place, nets, spec) for spec in plan}
    refs, lines = {}, []

    def log(line):
        print(line, flush=True)
        lines.append(line)

    log(f"26C | {hw} | torch {torch.__version__} | seed {report['seed']} | 192 unique edits")
    log(f"Thresholds {cuts} | None = exact alias | @fixed = 0.90 diagnostic")
    log("Only B_local groups same-round decisions. B_local_serial measures its original schedule.")
    log("Batch size 1 takes longer because each edit runs separately for every method.")
    log("Time includes routing. Inputs and old cache are ready. Hooks, checks and I/O are excluded.")
    log("Small batches cover all edits. Larger batches tile the same 192. No new test cases.")
    log("Correct is for 192 distinct edits. Drift counts include every slot in one pass.")
    log("ms/batch is the median. us/edit and time ratios use full-pass means. Lower is better.")
    provenance = dict(hardware=hw, torch=str(torch.__version__), seed=report["seed"],
                      source_run=args.run_dir.name, sizes=sizes, cuts=cuts, warmups=args.warmup,
                      minimum_timed_batches=args.repeats, solver=report["checkpoint"],
                      controller_hashes={k: digest(args.run_dir/(k+".pt")) for k in NETWORKS},
                      edits_sha256=digest(args.run_dir / "edits.json"), unique_edits=n)
    (folder / "settings.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with (folder / "drift.csv").open("x", newline="") as df, \
         (folder / "results.csv").open("x", newline="") as rf, \
         (folder / "timings.csv").open("x", newline="") as tf:
        drift = csv.writer(df)
        drift.writerow(["batch", "method", "edit_id", "tile", "group", "old_answer",
                        "new_answer", "old_rows", "new_rows", "decision_flips"])
        timing = csv.writer(tf)
        timing.writerow(["batch", "method", "sample", "chunk", "ms"])
        reference = audit(p, b, model, place, nets, plan, [data], [list(range(n))],
                          refs, edits, original, drift, set_reference=True)
        log("PASS | 192-edit reference reproduced from the saved audit. Serial and grouped masks match.")
        writer = None
        for size in sizes:
            indices = grids[size]
            print(f"Checking batch {size} ({len(indices)} batch(es) per pass)...", flush=True)
            chunks = [data] if size == n else [pack(data, ix) for ix in indices]
            results = reference if size == n else audit(
                p, b, model, place, nets, plan, chunks, indices, refs, edits, original, drift)
            samples = time_calls(p, funcs, chunks, device, args.repeats, args.warmup)
            add_times(results, samples, cuts)
            log(f"\nBatch {size} | {len(samples['fresh'])} timed batches per executed method")
            log("method             correct    rows  ms/batch   us/edit   /delta   /fresh  drift*")
            for name, row in results.items():
                if writer is None:
                    writer = csv.DictWriter(rf, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                for i, dt in enumerate(samples.get(name, [])):
                    timing.writerow([size, name, i, i % len(indices), dt])
                label = name + ("=exact" if row["schedule"] == "exact alias" else "")
                flag = "*" if row["changed_answers"] or row["changed_row_counts"] or row["changed_decisions"] else ""
                log(f"{label:18} {row['correct_unique']:3}/192 {row['rows_per_edit']:7.2f} "
                    f"{row['median_batch_ms']:9.3f} {row['us_per_edit']:9.2f} "
                    f"{row['time_over_delta']:8.2f} {row['time_over_fresh']:8.2f}  {flag}")
            for stream in (df, rf, tf):
                stream.flush()
            (folder / "summary.txt").write_text("\n".join(lines) + "\n")
            del chunks
    log("\n* Execution differs from B=192. Inspect drift.csv before comparing times.")
    log("Fallback rows share the exact measurement. @fixed may be unsafe. No training or transfer.")
    (folder / "summary.txt").write_text("\n".join(lines) + "\n")
    print("Share", folder / "summary.txt", "and", folder / "results.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT)
    ap.add_argument("--repeats", type=int, default=15, help="Minimum timed batches per method and size")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--output-root", type=Path, default=Path("runs"))
    opts = ap.parse_args()
    if min(opts.repeats, opts.warmup) < 1:
        ap.error("Use positive repeat and warmup counts.")
    with torch.no_grad():
        run(opts)

"""26D. Frozen addition reuse audit and a previous-round C_pool ablation.

Put beside scripts 23, 24, 26, 26b, 26c and 26c2. Use the original controller26 folder:
    python 26d_unseen_reuse.py gru_long_carry.pt runs/controller26_20270101T064310_106627Z --device cuda

Only C_prev is trained. The solver and the original five networks stay frozen.
C_prev uses the same 497-parameter architecture, initialization recipe, teacher
examples, labels, epoch count and development selection rule as C_pool. Two
current-round inputs are replaced by previous-round information. The local
features and downstream cues are preserved. Each policy uses its own decisions
at inference. Activation caches are specific to each original problem.

This audit is a fixed, balanced diagnostic of new 16-column units edits on
one solver. It is not a length, solver-scale or cross-task transfer experiment.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import runpy
import statistics

import torch


SEED, N, BATCH = 260129, 12288, 192


def prev_features(last, r, positions):
    """For every candidate j, summarize the immediately preceding round only."""
    n, w = last.shape
    distance = positions[:r, None] - positions[None, :]
    # Use the same spatial window and /W scale as C_pool, but from r-1.
    left = (distance > 0) & (distance <= w-r)
    overlap = (last[:, None, :] * left).sum(-1) / w
    previous_rate = last.sum(-1) / max(1, r-1)
    return torch.stack((overlap, previous_rate[:, None].expand(n, r)), dim=-1)


def replace_cues(dataset, n, w):
    """26's teacher orders its examples by round, then column, then edit."""
    v, s, y = dataset
    k = w*(w+1)//2
    if tuple(s.shape) != (k*n, 10) or tuple(y.shape) != (k*n,):
        raise ValueError("Unexpected teacher layout.")
    cues = s.clone().reshape(k, n, 10)
    labels = y.reshape(k, n)
    last = s.new_zeros((n, w))
    positions = torch.arange(w, device=s.device)
    start = 0
    for r in range(1, w+1):
        stop = start+r
        # Write features before looking at the teacher decisions for this round.
        cues[start:stop, :, 8:] = prev_features(last, r, positions).transpose(0, 1)
        last = torch.zeros_like(last)
        last[:, :r] = labels[start:stop].transpose(0, 1)
        start = stop
    if not torch.equal(cues[:, :, :8].reshape(-1, 8), s[:, :8]):
        raise RuntimeError("The eight original cues must remain intact.")
    return v, cues.reshape(-1, 10), y


def prev_rollout(p, g, model, place, net, th, serial, data):
    """Parallel across columns within a round. Still sequential across rounds."""
    x, old, cached, edited = data
    n, w = edited.shape
    positions = torch.arange(w, device=x.device)
    last = x.new_zeros((n, w))
    count = x.new_zeros((n,))
    h = old[0]
    for r in range(1, w+1):
        z = g["encode_round"](p, net, p["channels"](old, h, r))
        fixed = g["known_context"](cached, edited, last, r, positions)
        features = torch.cat((z, fixed, prev_features(last, r, positions)), dim=-1)
        if serial:  # matched schedule control, same model and same features
            logits = torch.cat([net.head(features[:, j]) for j in range(r)], dim=1)
        else:
            logits = net.head(features).squeeze(-1)  # [batch,r] in one head call
        copy = logits.sigmoid() >= th
        bi, col = (~copy).nonzero(as_tuple=True)
        stage = old[r].clone()
        if bi.numel():
            inp = torch.cat((x[bi, col], p["shift"](h)[bi, col]), dim=-1)
            stage[bi, col] = model.cell(inp, h[bi, col])
        h = stage
        last = torch.zeros_like(last)
        last[:, :r] = copy.float()
        count = count + last.sum(-1)
    return p["readout"](model, h, place), count.long()


def new_edits(p, splits):
    """Reconstruct known training/probe exclusions and block all 26 operands."""
    blocked, has24 = p["exclusions"]()
    if not has24:
        raise FileNotFoundError("Place the original 24_length_stability.py beside script 26.")
    for split in splits.values():
        for _, old, new in split:
            blocked.update(old)
            blocked.update(new)
    avoid = set(blocked)
    edits = p["examples"](N, SEED, blocked)
    if Counter(k for k, _, _ in edits) != Counter({k: N//3 for k in p["KINDS"]}):
        raise RuntimeError("Imbalanced groups.")
    for _, a, b in edits:
        values = set(a+b)
        if (len(values) != 3 or avoid.intersection(values) or sum(a) == sum(b)
                or any(x//10 != y//10 for x, y in zip(a, b))):
            raise RuntimeError("Overlapping operands or an invalid edit.")
        avoid.update(values)
    return edits


def make_cache(p, model, rows, place):
    """Keep every difficulty level, including mistakes on old or new inputs."""
    before = p["encode"]([a for _, a, _ in rows], place)
    x = p["encode"]([b for _, _, b in rows], place)
    old = p["dense"](model, before, place, cache=True)
    old_answers = p["readout"](model, old[-1], place).tolist()
    prob = model.digit_head(old[-1]).softmax(-1)
    top = prob.topk(2, dim=-1).values
    cached = (prob.argmax(-1), top[:, :, 0] - top[:, :, 1])
    edited = (before != x).any(-1)
    if not edited[:, 0].all() or edited[:, 1:].any() or min(old_answers) < 0:
        raise RuntimeError("Invalid edit or nonfinite old solve.")
    return (x, old, cached, edited), old_answers


def measure(fn, model, data, k, full=False, net=None, heads=0):
    """Hooks count real rows before timing. Truth is never passed to a policy."""
    costs, calls = [], []
    hook = model.cell.register_forward_pre_hook(lambda m, x: costs.append(x[0].shape[0]))
    head = None
    if net is not None:
        head = net.head.register_forward_pre_hook(lambda m, x: calls.append(1))
    try:
        answer, copies = fn(data)
    finally:
        hook.remove()
        if head is not None:
            head.remove()
    pred = answer.tolist()
    rows = ([data[0].shape[1]**2 if full else k]*len(pred)
            if copies is None else (k-copies).tolist())
    if min(pred) < 0 or sum(costs) != sum(rows) or len(calls) != heads:
        raise RuntimeError("Nonfinite output, wrong head schedule or wrong GRU workload.")
    return pred, rows


def train_prev(p, g, model, place, splits, report):
    with torch.no_grad():
        train = splits["train"]
        data, truth, fresh = p["prepare"](model, train, place)
        if not torch.equal(truth, fresh):
            raise RuntimeError("Pilot training answers changed.")
        dataset = replace_cues(p["teacher"](model, data, truth, place), len(train), p["W"])
        if (len(dataset[2]) != report["teacher"]["decisions"] or
                int(dataset[2].sum().item()) != report["teacher"]["safe"]):
            raise RuntimeError("Teacher totals changed. Check the original run and device.")
    # Keep gradients enabled here. The solver is frozen, only this new net is fitted.
    return p["fit"]("C_pool", dataset, report["epochs"], report["seed"])


def select_prev(p, g, model, place, net, dev):
    data, truth, fresh = p["prepare"](model, dev, place)
    scores = []
    for th in p["POLICY_THRESHOLDS"]:
        fn = partial(prev_rollout, p, g, model, place, net, th, False)
        pred, rows = measure(fn, model, data, p["K"], net=net, heads=p["W"])
        scores.append(dict(threshold=th, **p["metrics"](pred, rows, truth.tolist(), fresh.tolist())))
    return p["select"](scores), scores


def methods(p, b, g, model, place, nets, cuts):
    funcs, specs, aliases = {}, {}, {}
    for name in ("fresh", "exact", "delta"):
        def run(data, key=name):
            return p["execute"](model, data, place, key, None, cuts.get(key))
        funcs[name] = run
        specs[name] = (None, 0)
    for kind, net in nets.items():
        selected = cuts[kind]
        if selected is None:
            aliases[kind] = "exact"
        # Same-cutoff comparisons even when a model selected exact fallback.
        points = [selected, .90]
        if kind in ("C_pool", "C_prev"):
            points.append(.99)
        for th in dict.fromkeys(points):
            if th is None:
                continue
            key = kind if th == selected else f"{kind}@{th:.2f}"
            if kind == "C_prev":
                fn = partial(prev_rollout, p, g, model, place, net, th, False)
            elif kind == "B_local":
                fn = partial(b["grouped"], p, model, place=place, net=net, threshold=th)
            else:
                fn = partial(g["grouped_features"], p, model, place, net, th, "partial")
            funcs[key] = fn
            specs[key] = (net, p["W"] if kind in ("C_prev", "B_local") else p["K"])
    return funcs, specs, aliases


def schedule_check(p, b, c, g, model, place, held, net, th, repeats):
    """Time the SAME new policy two ways on the old 192-edit audit only."""
    data, _ = make_cache(p, model, held, place)
    traces, funcs = [], {}
    for serial in (True, False):
        name = "serial" if serial else "grouped"
        fn = partial(prev_rollout, p, g, model, place, net, th, serial)
        funcs[name] = fn
        traces.append(b["trace"](partial(fn, data), model, net.head, len(held),
                                 p["K"], th, p["K"] if serial else p["W"]))
    a, z = traces
    flips = int((a[1] != z[1]).sum().item())
    ok = not flips and torch.equal(a[2], z[2]) and torch.equal(a[3], z[3]) and a[4] == z[4]
    result = dict(threshold=th, original_edits=len(held), decision_flips=flips,
                  max_score_difference=float((a[0]-z[0]).abs().max().item()), equivalent=ok)
    if ok:
        samples = c["time_calls"](p, funcs, [data], place.device, repeats, 3)
        result["median_ms"] = {k: statistics.median(v) for k, v in samples.items()}
    return result


def wilson95(success, n):
    """Approximate intervals within an edit family under independent sampling."""
    if not n:
        return None, None
    z = 1.95996398454
    phat = success / n
    den = 1 + z*z/n
    mid = (phat + z*z/(2*n))/den
    half = z * ((phat*(1-phat)+z*z/(4*n))/n)**0.5 / den
    return max(0., mid-half), min(1., mid+half)


def paired_summary(p, edits, answers, costs, aliases, folder):
    truth = [sum(new) for _, _, new in edits]
    out = []
    for name in [*answers, *aliases]:
        path = aliases.get(name, name)
        for group in ("all", *p["KINDS"]):
            ids = [i for i, e in enumerate(edits) if group == "all" or e[0] == group]
            vals = [[values[i] for i in ids] for values in
                    (answers[path], costs[path], truth, answers["fresh"])]
            m = p["metrics"](*vals)
            delta_rows = sum(costs["delta"][i] for i in ids)
            m["saved_vs_delta"] = 1-m["rows"]/delta_rows if delta_rows else None
            m["harm_opportunities"] = sum(t == f for t, f in zip(vals[2], vals[3]))
            total = m["harm_opportunities"]
            m["harm_rate"] = m["harm"]/total if total else None
            # Do not treat a deliberately stratified mixture as one random sample.
            m["harm_lo95"], m["harm_hi95"] = (wilson95(m["harm"], total)
                                                  if group != "all" else (None, None))
            role = "fallback=exact" if name in aliases else ("diagnostic" if "@" in name else "primary")
            out.append(dict(method=name, group=group, role=role, **m))
    with (folder/"metrics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    return out


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def run(args):
    here = Path(__file__).resolve().parent
    p, b, c, g = [runpy.run_path(str(here/f)) for f in (
        "26_controller_pilot.py", "26b_batched_local.py", "26c_batch_scaling.py",
        "26c2_group_features.py")]
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. No automatic CPU fallback.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    hw = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    report, cuts, pilot, nets = c["load_run"](args.run_dir, p, device)
    splits = json.loads((args.run_dir/"edits.json").read_text())
    if report["sizes"] != {k: len(x) for k, x in splits.items()}:
        raise ValueError("Inconsistent pilot splits.")
    model = p["load_solver"](args.checkpoint, device)
    place = 10**torch.arange(p["W"], device=device, dtype=torch.long)
    folder = args.output_root / datetime.now(timezone.utc).strftime("reuse26d_%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    lines = []
    def log(line):
        print(line, flush=True)
        lines.append(line)
    log(f"26D | {hw} | torch {torch.__version__} | {folder}")
    log("Training C_prev only. Original solver, controllers and cuts stay frozen.")
    net = nets["C_prev"] = train_prev(p, g, model, place, splits, report)
    with torch.no_grad():
        cuts["C_prev"], scores = select_prev(p, g, model, place, net, splits["dev"])
        torch.save(dict(model=net.state_dict(), kind="C_prev", solver_sha256=p["SHA"],
                        threshold=cuts["C_prev"], seed=report["seed"],
                        features="eight pilot cues + left overlap and rate from r-1"),
                   folder/"C_prev.pt")
        write_json(folder/"frozen_thresholds.json", cuts)
        write_json(folder/"prev_dev.json", scores)
        log(f"Frozen cutoffs {cuts}. None = exact fallback. @ rows are diagnostics.")
        funcs, specs, aliases = methods(p, b, g, model, place, nets, cuts)
        # The schedule check never changes any threshold.
        timing_th = cuts["C_prev"] if cuts["C_prev"] is not None else .90
        check = schedule_check(p, b, c, g, model, place, pilot, net, timing_th, args.repeats)
        log(f"C_prev schedule check on original pilot only: {check}")
        log("Generating 12,288 new edits after freezing, 4,096 per group.")
        edits = new_edits(p, splits)
        (folder/"edits.json").write_text(json.dumps(edits))
        settings = dict(solver=p["SHA"], original_seed=report["seed"], epochs=report["epochs"],
                        source=args.run_dir.name, controllers={k:c["digest"](args.run_dir/(k+".pt"))
                        for k in c["NETWORKS"]}, seed=SEED, n=N, batch=BATCH, hardware=hw,
                        torch=str(torch.__version__), cuts=cuts, schedule=check,
                        pilot_edits=c["digest"](args.run_dir/"edits.json"),
                        audit_edits=c["digest"](folder/"edits.json"),
                        C_prev=c["digest"](folder/"C_prev.pt"))
        write_json(folder/"settings.json", settings)
        answers = {k: [] for k in funcs}
        costs = {k: [] for k in funcs}
        old_predictions = []
        batches = []
        for start in range(0, N, BATCH):
            data, old = make_cache(p, model, edits[start:start+BATCH], place)
            old_predictions.extend(old)
            if args.time and len(batches) < 4:
                batches.append(data)
            for name, fn in funcs.items():
                pred, rows = measure(fn, model, data, p["K"], name=="fresh", *specs[name])
                answers[name].extend(pred)
                costs[name].extend(rows)
            if (start+BATCH) % 1536 == 0:
                print(f"  Audited {start+BATCH}/{N}", flush=True)
        with (folder/"audit.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["edit_id", "group", "old_pred", "old_truth", "truth"] +
                            [field for k in funcs for field in (k, k+"_rows")])
            for i, (kind, old, new) in enumerate(edits):
                writer.writerow([i, kind, old_predictions[i], sum(old), sum(new)] +
                                [v for k in funcs for v in (answers[k][i], costs[k][i])])
        metrics = paired_summary(p, edits, answers, costs, aliases, folder)
        old_errors = sum(a != sum(e[1]) for a, e in zip(old_predictions, edits))
        exact_diffs = sum(a != b for a,b in zip(answers["fresh"], answers["exact"]))
        log(f"Old-solve errors retained: {old_errors}. Fresh/exact disagreements: {exact_diffs}.")
        if exact_diffs:
            log("WARNING: investigate exact replay drift before attributing errors.")
        log("New edits only. Harm = fresh correct made wrong. Rows = actual GRU updates per edit.")
        log("method             correct       harm rescue  rows  vs-delta    mistakes random/cascade/overflow")
        for x in metrics:
            if x["group"] != "all":
                continue
            key = x["method"]
            losses = [v["n"]-v["correct"] for v in metrics if v["method"]==key and v["group"]!="all"]
            label = key + ("=exact" if key in aliases else "")
            log(f"{label:18} {x['correct']:5}/{N} {x['harm']:5} {x['rescue']:5} "
                f"{x['rows_per_edit']:6.2f} {x['saved_vs_delta']:8.2%}     " + "/".join(map(str, losses)))
        for th in (.90, .99):
            def at(k):
                return k if cuts[k] == th else f"{k}@{th:.2f}"
            left, right = at("C_pool"), at("C_prev")
            t = [sum(e[2]) for e in edits]
            pairs = list(zip(answers[left], answers[right], t))
            log(f"At {th:.2f}, C_pool correct -> C_prev wrong: {sum(x==z!=y for x,y,z in pairs)} | "
                f"C_pool wrong -> C_prev correct: {sum(x!=z==y for x,y,z in pairs)}.")
        if args.time:
            samples = c["time_calls"](p, funcs, batches, device, args.repeats, 3)
            write_json(folder/"timings_ms.json", samples)
            log("Timing only: median ms per 192 edits cycling the first four batches. "
                "Includes routing, excludes preparation, hooks and file I/O.")
            for k, times in samples.items():
                log(f"{k:18} {statistics.median(times):.3f}")
        log("Per-group Wilson limits in metrics.csv approximate fresh-correct harm uncertainty under independent sampling.")
        log("One source solver, balanced units edits. No grid or reserved-test scoring.")
        (folder/"summary.txt").write_text("\n".join(lines)+"\n")
        print("Share",folder/"summary.txt","and",folder/"metrics.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    ap.add_argument("--time", action="store_true", help="Also time all active policies on four new batches.")
    ap.add_argument("--repeats", type=int, default=16)
    ap.add_argument("--output-root", type=Path, default=Path("runs"))
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("Positive repeat count required.")
    run(args)

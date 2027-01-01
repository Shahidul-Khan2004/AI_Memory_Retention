"""Experiment 26: first binary reuse controllers on a frozen 16-column solver.

Keep beside 23_unseen_solver.py and gru_long_carry.pt. Run:
    python 26_controller_pilot.py gru_long_carry.pt --device cuda

All edits change one units digit. All classifiers use the same teacher histories.
Only training consumes counterfactual labels. Validation chooses one threshold
per method. Evaluation measures free-running policies, including wrong sums.
A pilot on addition only. No grid data, reserved-test scoring, or solver training.
The optional 24_length_stability.py allows exclusion of its default 16-digit probes.

Teaching map
  A_raw     reads five paired 32-channel states and ten common cues.
  B_summary compresses the same five states to nine numbers, same common cues.
  B_local   removes the downstream and history cues from B_summary.
  B_linear  replaces B_summary's hidden layer with one logistic classifier.
  C_pool    encodes each 5-value channel tuple, then pools means and maxima.
  delta     uses a threshold on the previous own/incoming state changes.

Columns are units first. There are 136 possible decisions per edit. The probe
groups have equal weight by design. They do not estimate a natural edit mix.
All timings exclude cache construction, input encoding, hooks, file I/O and
the offline teacher. The same editing workload is used for all policies.
Threshold None indicates complete fallback to exact replay.
No threshold selection uses the audit outcomes. A fixed operating point is
shown for context only. Keep this audit separate from later final testing.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import runpy
import statistics
import time
from datetime import datetime, timezone

import torch
from torch import nn
import torch.nn.functional as F

W, H, BASE = 16, 32, 10**16
K = W * (W + 1) // 2
SHA = "c6960cc030059428362bde3b1af9eb3e1cff9882c42f90de92a7575d96dacdca"
KINDS = ("random", "cascade", "overflow")
MODELS = ("A_raw", "B_local", "B_summary", "B_linear", "C_pool")
POLICY_THRESHOLDS = (.5, .9, .97, .99, .999, .9999)
DELTA_THRESHOLDS = (0., .001, .01, .05, .1, .2)


def exclusions():
    # Regenerate only the input identities from script 23. No model evaluation.
    path = Path(__file__).with_name("23_unseen_solver.py")
    if not path.is_file():
        raise FileNotFoundError("Place this script beside your original 23_unseen_solver.py.")
    src = runpy.run_path(str(path))
    if src["CKPT"] != SHA:
        raise ValueError("Expected the 23_unseen_solver.py for gru_long_carry.pt.")
    blocked = src["prior_operands"]()
    rng = random.Random(src["AUDIT_SEED"])
    for kind, count in (("uniform",100000), ("long_carry",9000), ("both_end_zero",5000)):
        src["generate"](kind, count, rng, blocked)
    # Exclude default 24 inputs at this width if that optional script is present.
    path24 = path.with_name("24_length_stability.py")
    if path24.is_file():
        for _, pairs in runpy.run_path(str(path24))["groups"](W, 20270102, 2000, 256):
            blocked.update(int(v) for p in pairs for v in p)
    blocked.update([0, 1, 125, 127, 128, 244, 999, BASE - 1])
    return blocked, path24.is_file()


def examples(n, seed, blocked):
    """Triples of distinct operands never repeat across edits, including swaps."""
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        kind = KINDS[len(rows) % 3]
        a, b = rng.randrange(BASE), rng.randrange(BASE)
        if kind == "random":
            c = a - a%10 + (a%10 + rng.randrange(1,10))%10
        else:
            # Set low columns to sum to 9. The edit starts or removes a carry.
            length = W if kind == "overflow" else rng.randrange(2,W)
            a = a - a%10 + rng.randrange(9)
            p = 10**length
            b = b - b%p + p - 1 - a%p
            if length < W:
                # Stop the chain by choosing a sum <=8 in the next column.
                x = rng.randrange(9)
                y = rng.randrange(9-x)
                a += (x - (a//p)%10)*p
                b += (y - (b//p)%10)*p
            c = a + 1
            if rng.randrange(2):
                a, c = c, a
        if len({a,b,c}) != 3 or blocked.intersection((a,b,c)):
            continue
        blocked.update((a,b,c))
        old, new = (a,b), (c,b)
        if rng.randrange(2):
            old, new = old[::-1], new[::-1]
        if sum(u!=v for u,v in zip(old,new)) != 1 or a//10 != c//10:
            raise RuntimeError("Bad edit")
        rows.append((kind,old,new))
    return rows


def load_solver(path, device):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Use the unmodified gru_long_carry.pt from 25A.")
    m = nn.Module()
    m.cell = nn.GRUCell(20+H,H)
    m.digit_head, m.overflow_head = nn.Linear(H,10), nn.Linear(H,2)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    return m.to(device).eval().requires_grad_(False)


def encode(pairs, place):
    ab = torch.tensor(pairs, device=place.device, dtype=torch.long)
    digits = (ab[:,None,:] // place[None,:,None]) % 10
    return F.one_hot(digits,10).flatten(2).float()


def shift(h):
    return F.pad(h[:,:-1], (0,0,1,0))


def update(m, x, h, width):
    inp = torch.cat((x[:,:width],shift(h)[:,:width]), dim=-1)
    return m.cell(inp.reshape(-1,20+H),h[:,:width].reshape(-1,H)).reshape(-1,width,H)


def readout(m, h, place):
    scores, bit = m.digit_head(h), m.overflow_head(h[:,-1])
    ans = (scores.argmax(-1)*place).sum(-1) + bit.argmax(-1)*BASE
    valid = torch.isfinite(scores).all(-1).all(-1) & torch.isfinite(bit).all(-1)
    return torch.where(valid,ans,-1)


def dense(m, x, place, cache=False):
    h = x.new_zeros((len(x), W, H))
    states = [h]
    for _ in range(W):
        h = update(m, x, h, W)
        if cache:
            states.append(h)
    if cache:
        return states
    return readout(m,h,place)


def exact(m, x, old, place):
    h = old[0]
    for r in range(1,W+1):
        h = torch.cat((update(m,x,h,r),old[r][:,r:]),dim=1)
    return readout(m,h,place)


def prepare(m, rows, place):
    before = encode([a for _,a,b in rows], place)
    x = encode([b for _,a,b in rows], place)
    old = dense(m,before,place,cache=True)
    old_truth = torch.tensor([sum(a) for _,a,b in rows],device=x.device)
    truth = torch.tensor([sum(b) for _,a,b in rows],device=x.device)
    fresh = dense(m,x,place)
    if (fresh < 0).any() or not torch.equal(readout(m,old[-1],place), old_truth):
        raise RuntimeError("Original solve failed or nonfinite output. Inspect the frozen solver.")
    if not torch.equal(exact(m,x,old,place), fresh):
        raise RuntimeError("Structural replay disagrees with fresh. Inspect numerical precision.")
    # Cache old output predictions, never the new targets or a fresh new trajectory.
    prob = m.digit_head(old[-1]).softmax(-1)
    top = prob.topk(2,dim=-1).values
    cached = (prob.argmax(-1), top[:,:,0]-top[:,:,1])
    edited = (x != before).any(-1)
    if not (edited[:,0].all() and not edited[:,1:].any()):
        raise RuntimeError("Only units edits have the triangular replay schedule.")
    return (x,old,cached,edited), truth, fresh


# ---- Inputs available BEFORE executing the prospective update -----------------
def channels(old, h, r):
    # Five aligned values per hidden coordinate. The final member is cached
    # at this round on the OLD problem. h contains the current rollout at r-1.
    prev = old[r-1]
    return torch.stack((prev[:,:r],h[:,:r],shift(prev)[:,:r],shift(h)[:,:r],
                        old[r][:,:r]),dim=-1)   # [batch, r, H, 5]


def rms(x):
    return x.square().mean(dim=-1).sqrt()


def summarize(v):
    # Scale-comparable changes, cosine scores and magnitudes, all per example.
    a,b,c,d,e = v.unbind(-1)
    left, right = rms(a)+rms(b), rms(c)+rms(d)
    return torch.stack((rms(a-b)/(left+1e-6), rms(c-d)/(right+1e-6),
                        F.cosine_similarity(a,b,dim=-1,eps=1e-6),
                        F.cosine_similarity(c,d,dim=-1,eps=1e-6),
                        rms(a),rms(b),rms(c),rms(d),rms(e)),dim=-1)


def context(cached, edited, r, j, last, current, count):
    # No input sums, teacher labels, absolute digit classes or new logits.
    digit, gap = cached
    span = W-r
    end = min(W,j+span+1)
    zeros = count.new_zeros(count.shape)
    if end > j+1:
        agree = (digit[:,j+1:end] == digit[:,j:j+1]).float().mean(-1)
    else:
        agree = zeros
    # Earlier sites at this round whose possible final effects intersect ours.
    start = max(0,j-span)
    overlap = current[:,start:j].sum(-1)/W
    prior = (count + current[:,:j].sum(-1))/max(1,r*(r-1)//2+j)
    return torch.stack((edited[:,j].float(),zeros+r/W,          # shared local cues
                        zeros+(end-j-1)/(W-1),gap[:,j],
                        gap[:,j:end].amin(-1),agree,last[:,j],
                        last[:,j-1] if j else zeros,overlap,prior),dim=-1)


def teacher(m, data, truth, place):
    """Batched 25B. At each site, try a copy and complete ALL later rounds.
    Offline labeling may compute both alternatives. Deployment never does.
    """
    x,old,cached,edited = data
    h = old[0]
    count = x.new_zeros((len(x),))
    last = x.new_zeros((len(x),W))
    bank, cues, labels = [],[],[]
    for r in range(1,W+1):
        v = channels(old,h,r)
        now = torch.zeros_like(last)
        # Simultaneous GRU row outputs depend only on the preceding round.
        stage = torch.cat((update(m,x,h,r),old[r][:,r:]),dim=1)
        for j in range(r):
            bank.append(v[:,j])
            cues.append(context(cached,edited,r,j,last,now,count))
            trial = stage.clone()
            trial[:,j] = old[r][:,j]
            for t in range(r+1,W+1):
                trial = torch.cat((update(m,x,trial,t),old[t][:,t:]),dim=1)
            answer = readout(m,trial,place)
            good = (answer == truth)
            stage[:,j] = torch.where(good[:,None],old[r][:,j],stage[:,j])
            now[:,j] = good.float()
            labels.append(good.float())
        h,last,count = stage,now,count+now.sum(-1)
    if not torch.equal(readout(m,h,place),truth):
        raise RuntimeError("Teacher violated its whole-answer invariant.")
    return torch.cat(bank),torch.cat(cues),torch.cat(labels)


class Controller(nn.Module):
    """One scalar logit. Larger means more evidence for copying."""
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        if kind == "C_pool":
            self.phi = nn.Sequential(nn.Linear(5,8),nn.ReLU())
        dim = {"A_raw":H*5, "C_pool":16}.get(kind,9)
        n = dim + (2 if kind=="B_local" else 10)
        self.head = nn.Linear(n,1) if kind=="B_linear" else nn.Sequential(
            nn.Linear(n,16), nn.ReLU(), nn.Linear(16,1))

    def forward(self,v,s):
        if self.kind=="A_raw":
            z = v.flatten(1)
        elif self.kind=="C_pool":
            # Same small map on every channel. Output has 16 entries at any width.
            z = self.phi(v)
            z = torch.cat((z.mean(1),z.amax(1)),dim=1)
        else:
            z = summarize(v)
        if self.kind=="B_local":
            s = s[:,:2]
        return self.head(torch.cat((z,s),dim=1)).squeeze(-1)


def fit(kind, dataset, epochs, seed):
    v,s,y = dataset
    torch.manual_seed(seed)
    net = Controller(kind).to(v.device)
    opt = torch.optim.Adam(net.parameters(),lr=.004)
    loss_fn = nn.BCEWithLogitsLoss()
    # Keep shuffles identical across ablations, regardless of parameter count.
    rng = torch.Generator(device=v.device).manual_seed(seed+1)
    for _ in range(epochs):
        for ids in torch.randperm(len(y),device=v.device,generator=rng).split(1024):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(v[ids],s[ids]),y[ids])
            loss.backward()
            opt.step()
    if any(not torch.isfinite(p).all() for p in net.parameters()):
        raise RuntimeError("Non-finite controller parameters.")
    return net.eval().requires_grad_(False)


def rollout(m, data, place, net, threshold):
    """Learner sees only its own prefix. No sum, oracle, or current fresh state.
    A scalar rule uses max RMS change in own and incoming state (unedited only).
    """
    x,old,cached,edited = data
    h = old[0]
    last = x.new_zeros((len(x),W))
    count = x.new_zeros((len(x),))
    for r in range(1,W+1):
        v = channels(old,h,r)
        now = torch.zeros_like(last)
        if net is None:
            a,b,c,d,_ = v.unbind(-1)
            delta = torch.maximum(rms(a-b),rms(c-d))
            now[:,:r] = ((delta<=threshold) & ~edited[:,:r]).float()
        else:
            for j in range(r):
                s = context(cached,edited,r,j,last,now,count) if net.kind!="B_local" else (
                    torch.stack((edited[:,j].float(),count.new_full(count.shape,r/W)),dim=-1))
                score = net(v[:,j],s).sigmoid()
                now[:,j] = (score>=threshold).float()
        # Only gathered rows cross the GRU boundary. A default copy comes
        # from the old solve at the SAME round. This code actually skips work.
        batch, col = (now[:,:r]==0).nonzero(as_tuple=True)
        stage = old[r].clone()
        if batch.numel():
            inp = torch.cat((x[batch,col],shift(h)[batch,col]),dim=-1)
            stage[batch,col] = m.cell(inp,h[batch,col])
        h,last,count = stage,now,count+now.sum(-1)
    return readout(m,h,place), count.long()


def execute(m, data, place, mode, net=None, threshold=None):
    x,old,_,_ = data
    if mode == "fresh":
        return dense(m,x,place), None
    if mode == "exact" or threshold is None:
        return exact(m,x,old,place), None
    return rollout(m,data,place,net,threshold)


def audited(m, data, place, mode, net=None, threshold=None):
    actual = []
    hook = m.cell.register_forward_pre_hook(
        lambda module, inputs: actual.append(inputs[0].shape[0]))
    try:
        pred, copies = execute(m,data,place,mode,net,threshold)
    finally:
        hook.remove()
    n = len(pred)
    if (pred < 0).any():
        raise RuntimeError("Non-finite logits during evaluation.")
    if copies is None:
        per_edit = [W*W if mode=="fresh" else K]*n
    else:
        per_edit = (K-copies).tolist()
    if sum(per_edit) != sum(actual):
        raise RuntimeError("GRU forward hook and dispatch counts disagree.")
    return pred.tolist(),per_edit,len(actual)


def metrics(pred, rows, truth, fresh):
    n=len(pred)
    return dict(n=n, correct=sum(p==t for p,t in zip(pred,truth)),
                agree=sum(p==f for p,f in zip(pred,fresh)),
                harm=sum(f==t and p!=t for p,t,f in zip(pred,truth,fresh)),
                rescue=sum(f!=t and p==t for p,t,f in zip(pred,truth,fresh)),
                rows=sum(rows), rows_per_edit=sum(rows)/n,
                saved_vs_exact=1-sum(rows)/(K*n))


def select(scores):
    # Accuracy first. If no tested active policy passes, execute exact replay.
    feasible = [s for s in scores if s["harm"]==0 and s["rows"]<K*s["n"]]
    if not feasible:
        return None
    return min(feasible,key=lambda s:(s["rows"],-s["agree"]))["threshold"]


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def timed(fn, device, repeats):
    # Hook-free median. Cache build, encoding, label generation and I/O excluded.
    fn()
    samples=[]
    for _ in range(repeats):
        sync(device)
        t=time.perf_counter()
        fn()
        sync(device)
        samples.append((time.perf_counter()-t)*1000)
    return statistics.median(samples)


def describe(name,score):
    s=score
    th="exact" if s["threshold"] is None else str(s["threshold"])
    saved = format(s["saved_vs_exact"], ".2%")
    if name == "fresh":
        th, saved = "-", "-"
    return (f"{name:18} {th:>7} {s['correct']:4}/{s['n']:<4} {s['harm']:4} "
            f"{s['rows_per_edit']:8.2f} {saved:>8} {s['batch_ms']:10.2f}")


def run(args):
    device = torch.device("cuda:0" if args.device=="cuda" else "cpu")
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select --device cpu for an explicit CPU run.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    m = load_solver(args.checkpoint,device)
    place = 10**torch.arange(W,device=device,dtype=torch.long)
    folder=Path("runs")/datetime.now(timezone.utc).strftime("controller26_%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True,exist_ok=False)
    hw = torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"
    print(f"26 | {hw} | torch {torch.__version__} | seed {args.seed} | {folder}",flush=True)
    print("Building disjoint addition edits. No reserved solver evaluation.",flush=True)
    blocked,excluded24=exclusions()
    splits={k: examples(n,args.seed+i,blocked)
            for i,(k,n) in enumerate([("train",args.train),("dev",args.dev),("audit",args.audit)])}
    del blocked
    (folder/"edits.json").write_text(json.dumps(splits))
    report=dict(checkpoint=SHA, hardware=hw, torch=str(torch.__version__), seed=args.seed,
                epochs=args.epochs, sizes={k:len(x) for k,x in splits.items()},
                excluded_default_24=excluded24, repeats=args.repeats, methods={},
                scope="Units edits, balanced pilot. Timing covers a batch after old cache and inputs are ready.")
    with torch.no_grad():
        data,truth,fresh = prepare(m,splits["train"],place)
        if not torch.equal(truth,fresh):
            raise RuntimeError("Training contains fresh errors. Do not label failed solves.")
        sync(device)
        t=time.perf_counter()
        dataset=teacher(m,data,truth,place)
        labels=dataset[2]
        report["teacher"]=dict(decisions=len(labels),safe=int(labels.sum().item()))
        report["teacher"]["seconds"]=time.perf_counter()-t
        if len(labels) != K*args.train:
            raise RuntimeError("Incorrect number of training decisions")
        print("Offline training labels", report["teacher"],flush=True)
        if not (0 < report["teacher"]["safe"] < len(labels)):
            raise RuntimeError("Expected both safe and unsafe labels.")
        del data,truth,fresh
    models={}
    for kind in MODELS:
        models[kind]=fit(kind,dataset,args.epochs,args.seed)
        print(f"Trained {kind} | {sum(p.numel() for p in models[kind].parameters())} parameters",flush=True)
    del dataset
    # Do not access audit outcomes until every development decision is frozen.
    with torch.no_grad():
        dev,truth,fresh=prepare(m,splits["dev"],place)
        truth,fresh=truth.tolist(),fresh.tolist()
        selected={}
        for mode,net in [("delta",None),*models.items()]:
            scores=[]
            for th in (DELTA_THRESHOLDS if mode=="delta" else POLICY_THRESHOLDS):
                p,rows,_=audited(m,dev,place,mode,net,th)
                scores.append(dict(threshold=th,**metrics(p,rows,truth,fresh)))
            threshold=select(scores)
            selected[mode]=threshold
            report["methods"][mode]=dict(validation=scores,chosen=threshold,
                                          parameters=sum(p.numel() for p in net.parameters()) if net else 0)
            if net is not None:
                torch.save(dict(model=net.state_dict(),kind=mode,seed=args.seed,threshold=threshold,
                                solver_sha256=SHA),folder/(mode+".pt"))
        (folder/"frozen_thresholds.json").write_text(json.dumps(selected,indent=2))
        print("Development thresholds (None = fallback to exact):",selected,flush=True)
        del dev
        audit,truth,fresh=prepare(m,splits["audit"],place)
        truth,fresh=truth.tolist(),fresh.tolist()
        checks=[("fresh", "fresh", None),("exact","exact",None)]
        for mode,th in selected.items():
            checks.append((mode,mode,th))
            # Keep the predeclared reference even if validation selected fallback.
            ref=.01 if mode=="delta" else .9
            if th!=ref:
                checks.append((mode+"@fixed",mode,ref))
        report["audit"]={}
        lines=[f"{hw} | seed {args.seed} | {args.audit} edits | {args.repeats} timed repeats",
               "Whole = exact mathematical sum. Harm = correct fresh solve made wrong.",
               "Rows per edit. Saved vs 136. Milliseconds per whole batch including routing.",
               "Fixed means 0.9 for learned scores or 0.01 for the delta rule. Exact means fallback.",
               "Method               cut    whole  harm     rows    saved   batch ms"]
        with (folder/"audit.csv").open("x",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["method","edit_id","group","truth","fresh","prediction","gru_rows"])
            for name,mode,th in checks:
                net=models.get(mode)
                pred,rows,calls=audited(m,audit,place,mode,net,th)
                if mode in ("fresh","exact") and pred!=fresh:
                    raise RuntimeError("Non-reproducible baseline.")
                ms=timed(lambda: execute(m,audit,place,mode,net,th),device,args.repeats)
                sc=dict(threshold=th,batch_ms=ms,gru_calls_per_batch=calls,
                        **metrics(pred,rows,truth,fresh))
                sc["by_group"]={}
                for group in KINDS:
                    ids=[i for i,e in enumerate(splits["audit"]) if e[0]==group]
                    sc["by_group"][group]=metrics(*[[v[i] for i in ids] for v in (pred,rows,truth,fresh)])
                for i,(kind,_,_) in enumerate(splits["audit"]):
                    writer.writerow([name,i,kind,truth[i],fresh[i],pred[i],rows[i]])
                report["audit"][name]=sc
                lines.append(describe(name,sc))
        lines.append("Correct by group for selected policies (random / cascade / overflow)")
        for name,sc in report["audit"].items():
            if "@fixed" not in name:
                groups = sc["by_group"]
                lines.append(f"{name:18} " + " / ".join(
                    f"{groups[g]['correct']}/{groups[g]['n']}" for g in KINDS))
        lines.append("No transfer result. Fresh and replay use the same frozen solver.")
        print("\n".join(lines))
        (folder/"summary.txt").write_text("\n".join(lines)+"\n")
        (folder/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("Share",folder/"summary.txt","and report.json for group-level results.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path,nargs="?",default=Path("gru_long_carry.pt"))
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--seed",type=int,default=260126)
    p.add_argument("--train",type=int,default=384)
    p.add_argument("--dev",type=int,default=96)
    p.add_argument("--audit",type=int,default=192)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--repeats",type=int,default=5)
    args=p.parse_args()
    if any(n<3 or n%3 for n in [args.train,args.dev,args.audit]) or min(args.epochs,args.repeats)<1:
        p.error("Each split size must be a positive multiple of 3. Epochs and repeats must be positive.")
    run(args)


if __name__=="__main__":
    main()

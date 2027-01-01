"""Frozen solver audit, standalone Python 3.10+ and PyTorch 2.1+.
Run: python 23_unseen_solver.py gru_long_carry.pt --device cuda
No training, replay, calibration, or reserved test scoring. Designed for the
original GRU_Retraining.zip. Only the specified, trusted checkpoint is loaded.
The prior generators are included to reproduce the exact exclusion list.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import random

CKPT = "c6960cc030059428362bde3b1af9eb3e1cff9882c42f90de92a7575d96dacdca"
AUDIT_SEED = 20270101
W = 16
BASE = 10**W
WIDTH = 16
HIDDEN = 32
DATA_SEED = 20261227   # Keep data fixed when changing --seed (initial weights).
EXAMPLES = [(128, 244), (125, 244), (127, 244), (999, 1),
            (10**WIDTH - 1, 1), (10**WIDTH - 1, 10**WIDTH - 1)]


# ------------------ 1. Data, stored units first ------------------

def make_splits():
    """Avoid duplicate and operand-swapped problems across splits."""
    rng = random.Random(DATA_SEED)
    used = {tuple(sorted(pair)) for pair in EXAMPLES}

    def sample(chain=False):
        while True:
            a, b = [rng.randrange(10**WIDTH) for _ in range(2)]
            if chain:
                # Force a carry, then propagate it through pairs summing to 9.
                # The chain can start at any valid column and reach overflow.
                length = rng.randint(4, WIDTH)
                start = rng.randint(0, WIDTH - length)
                for i in range(start, start + length):
                    p = 10**i
                    x = (a // p) % 10
                    if i == start:
                        x = rng.randint(1, 9)
                        a += (x - (a // p) % 10) * p
                        y = rng.randint(10 - x, 9)
                    else:
                        y = 9 - x
                    b += (y - (b // p) % 10) * p
            key = tuple(sorted((a, b)))
            if key not in used:
                used.add(key)
                return a, b

    train = [sample() for _ in range(8000)] + [sample(True) for _ in range(2000)]
    return {
        "train": train,
        "natural_dev": [sample() for _ in range(1000)],
        "stress_dev": [sample(True) for _ in range(500)],
        # Reserved only. No training, selection or metric uses these examples.
        "natural_test": [sample() for _ in range(2000)],
        "stress_test": [sample(True) for _ in range(500)],
    }

PROBE_SEED = 20261228


def probe_sets(splits):
    # Disjoint from every original split, including swapped pairs. The fixed
    # diagnostics themselves include swapped operands and can overlap each other.
    used = {tuple(sorted(p)) for pairs in splits.values() for p in pairs}
    rng = random.Random(PROBE_SEED)

    def keep(items):
        return [p for p in items if tuple(sorted(p)) not in used]

    yield 'all_0_to_99', keep([(a, b) for a in range(100) for b in range(100)])
    yield 'repeated_digits', keep([(int(str(a)*W), int(str(b)*W)) for a in range(10) for b in range(10)])
    yield 'all_nines_plus_one', keep([(10**k-1, 1) for k in range(1,W+1)])

    def distinct(count, generate):
        result = []
        while len(result) < count:
            p = generate()
            key = tuple(sorted(p))
            if key not in used:
                used.add(key)
                result.append(p)
        return result

    # Every start position and every possible length. At the start a carry
    # is generated, then it propagates across pairs whose digits sum to nine.
    # Outside the requested segment, random columns may extend the cascade.
    def cascade(j, length):
        a, b = rng.randrange(BASE), rng.randrange(BASE)
        for col in range(j, j + length):
            power = 10**col
            if col == j:
                u = rng.randrange(1,10)
                v = rng.randrange(10-u,10)
            else:
                u = rng.randrange(10)
                v = 9-u
            a += (u - (a//power)%10)*power
            b += (v - (b//power)%10)*power
        return a, b

    yield 'carry_start_and_length', [p for j in range(W) for k in range(1,W-j+1)
                                     for p in distinct(50, lambda: cascade(j,k))]
    yield 'both_end_zero', distinct(5000, lambda: (10*rng.randrange(BASE//10),10*rng.randrange(BASE//10)))
    yield 'random', distinct(50000, lambda: (rng.randrange(BASE),rng.randrange(BASE)))

SEED = 285021
EPOCHS = 8

def draw(rng, used):
    batch = []
    while len(batch) < 8192:
        # Half uniform. Half enrich ambiguous carries, low and high digit pairs
        # and zero messages at many positions, without singling out the units.
        a,b = rng.randrange(10**16),rng.randrange(10**16)
        if len(batch) % 2:
            for i in range(16):
                case = rng.randrange(10)
                if case >= 5:
                    continue
                if case == 0:
                    u = v = 0
                elif case == 1:
                    u = v = 9
                elif case in (2,3):
                    u = rng.randrange(10)
                    v = 9-u
                else:
                    u = rng.randrange(1,10)
                    v = 10-u
                place = 10**i
                a += (u - a//place%10)*place
                b += (v - b//place%10)*place
        key = tuple(sorted((a,b)))
        if key not in used:
            used.add(key)
            batch.append((a,b))
    rng.shuffle(batch)
    return batch

def prior_operands():
    # Reconstruct training pairs in the exact order used by script 21.
    s = make_splits()
    used = {tuple(sorted(p)) for group in s.values() for p in group}
    for _, group in probe_sets(s):
        used.update(tuple(sorted(p)) for p in group)
    rng = random.Random(SEED)
    pairs = list(s['train'])
    for _ in range(EPOCHS):
        pairs.extend(draw(rng,used))
    # Include examples where a carry first reaches the target column late.
    # Exclude all prior diagnostic sets, as well as every original split.
    prev = random.Random(886139)
    for suffix in [(10*a+u,10*b+v) for a in range(100) for b in range(100)
                   for u,v in ((0,0),(9,1))]+[None]*50000:
        while True:
            a,b=([prev.randrange(10**13)*1000+t for t in suffix] if suffix is not None else
                 (prev.randrange(10**16),prev.randrange(10**16)))
            k=tuple(sorted((a,b)))
            if k not in used and a+b not in (10**16-1,10**16):
                used.add(k)
                break
    er = random.Random(707701)
    done = 0
    while done<16384:
        pair=(er.randrange(10**16),er.randrange(10**16))
        ed=list(pair)
        j=er.randrange(2)
        base=10**(done%16)
        d=ed[j]//base%10
        ed[j]+=((d+er.randrange(1,10))%10-d)*base
        if any(tuple(sorted(v)) in used or sum(v) in (10**16-1,10**16) for v in (pair,ed)):
            continue
        used.update(tuple(sorted(v)) for v in (pair,ed))
        done+=1
    extra = random.Random(102487)
    for length in range(8,17):
        for _ in range(2048):
            while True:
                start = extra.randrange(17-length)
                a,b = extra.randrange(10**16),extra.randrange(10**16)
                for i in range(start,start+length):
                    u = extra.randrange(int(i==start),10)
                    v = extra.randrange(10-u,10) if i==start else 9-u
                    base = 10**i
                    a += (u - a//base%10)*base
                    b += (v - b//base%10)*base
                key = tuple(sorted((a,b)))
                if key not in used and a+b not in (10**16-1,10**16):
                    used.add(key)
                    pairs.append((a,b))
                    break

    if len(pairs) != 93968 or len({tuple(sorted(p)) for p in pairs}) != 93968:
        raise RuntimeError("Training reconstruction mismatch.")
    blocked = {v for pair in used for v in pair}
    blocked.update(v for p in EXAMPLES for v in p)
    # Include all original reserved pairs and the old paired-carry diagnostics.
    rng = random.Random(2731)
    used = {tuple(sorted(pair)) for pairs in s.values() for pair in pairs}
    before, after = [], []
    while len(before) < 4096:
        # The numbers sum to sixteen nines. Change only the first operand's units digit.
        a = 10*rng.randrange(10**15) + rng.randrange(9)
        b = 10**16 - 1 - a
        keys = {tuple(sorted((v,b))) for v in (a,a+1)}
        if keys & used:
            continue
        used.update(keys)
        before.append((a,b))
        after.append((a+1,b))

    blocked.update(v for pair in used for v in pair)
    # Include the fresh follow-up from script 22.
    used={tuple(sorted(pair)) for v in s.values() for pair in v}
    rng=random.Random(7920491)
    for name,size in [('uniform',16384),('long',8192)]:
        pairs=[]
        while len(pairs)<size:
            a,b=rng.randrange(10**16),rng.randrange(10**16)
            if name=='long':
                length = 8+len(pairs)%9
                start = rng.randrange(17-length)
                for i in range(start,start+length):
                    u=rng.randrange(int(i==start),10)
                    v=rng.randrange(10-u,10) if i==start else 9-u
                    base10=10**i
                    a+=(u-a//base10%10)*base10
                    b+=(v-b//base10%10)*base10
            key=tuple(sorted((a,b)))
            if key not in used:
                used.add(key)
                pairs.append((a,b))

    blocked.update(v for pair in used for v in pair)
    blocked.update((10, 11, 20, 1000000000000128))
    return blocked


def generate(kind, n, rng, blocked):
    """New numbers in both positions. No number is repeated across groups."""
    result = []
    while len(result) < n:
        a, b = rng.randrange(BASE), rng.randrange(BASE)
        if kind == 'both_end_zero':
            a, b = a-a%10, b-b%10
        elif kind == 'long_carry':
            # Each length 8 through 16 gets the same number of forced chains.
            length = 8 + len(result) % 9
            start = rng.randrange(17-length)
            for j in range(start, start+length):
                scale = 10**j
                u = rng.randrange(int(j==start), 10)
                v = rng.randrange(10-u,10) if j==start else 9-u
                a += (u - a//scale%10)*scale
                b += (v - b//scale%10)*scale
        if a == b or a in blocked or b in blocked:
            continue
        blocked.update((a,b))
        result.append((a,b))
    return result


def score(model, pairs, device, out, name):
    """The model receives only the digits. Python integers supply the answer key."""
    import torch
    from torch.nn import functional as F
    places = 10**torch.arange(16, dtype=torch.int64)
    bad = torch.zeros(17,dtype=torch.int64)
    errors = 0
    examples = []
    digest = hashlib.sha256()
    for j in range(0,len(pairs),256):
        part = pairs[j:j+256]
        ab = torch.tensor(part, dtype=torch.int64)
        digits = ab[:,None,:] // places[None,:,None] % 10
        x = F.one_hot(digits,10).flatten(2).float().to(device)
        logits, overflow = model(x)
        if logits.device != x.device or overflow.device != x.device:
            raise RuntimeError('Unexpected device.')
        if not (torch.isfinite(logits).all() and torch.isfinite(overflow).all()):
            raise RuntimeError('Non-finite logits.')
        d = logits.argmax(-1).cpu()
        bit = overflow.argmax(-1).cpu()
        answers = (d*places).sum(-1) + BASE*bit
        truth = torch.tensor([a+b for a,b in part],dtype=torch.int64)
        bad[:16] += (d != (truth[:,None]//places)%10).sum(0)
        bad[16] += (bit != truth//BASE).sum()
        for (a,b),pred,expected in zip(part,answers.tolist(),truth.tolist()):
            digest.update(f"{a},{b}\n".encode())
            ok = pred == expected
            out.writerow((name,a,b,pred,expected,int(ok)))
            if not ok:
                errors += 1
                if len(examples)<5:
                    examples.append(dict(a=a,b=b,got=pred,expected=expected))
    n = len(pairs)
    result = dict(count=n,whole_correct=n-errors,whole_errors=errors,
                  whole_accuracy=(n-errors)/n,digit_accuracy=1-int(bad[:16].sum())/(16*n),
                  overflow_accuracy=1-int(bad[-1])/n,errors_by_column_units_first=bad.tolist(),
                  first_errors=examples,pair_sha256=digest.hexdigest())
    print(f"{name}: {n-errors:,}/{n:,} whole sums ({result['whole_accuracy']:.5%}) | "
          f"wrong {errors:,} | digit {result['digit_accuracy']:.6%} | overflow {result['overflow_accuracy']:.5%}",flush=True)
    for case in examples:
        print(" ",case)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path,nargs='?',default=Path('gru_long_carry.pt'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args = p.parse_args()
    import torch
    from torch import nn
    import torch.nn.functional as F
    if args.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable. Check your active environment or explicitly pass --device cpu.')
    if not args.checkpoint.is_file():
        p.error('Checkpoint not found. Run from the extracted GRU_Retraining folder.')
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=CKPT:
        p.error('Expected the unmodified gru_long_carry.pt from GRU_Retraining.zip.')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    device=torch.device('cuda:0' if args.device=='cuda' else 'cpu')
    hw=torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU'
    print(f'Frozen solver | {torch.__version__} | {hw} | seed {AUDIT_SEED}',flush=True)
    class ColumnSolver(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = nn.GRUCell(20 + HIDDEN, HIDDEN)
            self.digit_head = nn.Linear(HIDDEN, 10)
            self.overflow_head = nn.Linear(HIDDEN, 2)

        def forward(self, x, rounds=WIDTH, all_rounds=False):
            """x has shape [batch, width, 20]. All columns update synchronously."""
            batch, width, _ = x.shape
            h = x.new_zeros(batch, width, HIDDEN)
            states = []
            for _ in range(rounds):
                message = F.pad(h[:, :-1], (0, 0, 1, 0))
                inputs = torch.cat((x, message), dim=-1)
                h = self.cell(inputs.reshape(-1, 20 + HIDDEN),
                              h.reshape(-1, HIDDEN)).reshape(batch, width, HIDDEN)
                if all_rounds:
                    states.append(h)

            if all_rounds:
                # Reuse the overflow head to supervise carries at EVERY column.
                # This adds no parameters. Only hidden vectors travel between cells.
                trace = torch.stack(states, dim=1)
                return self.digit_head(trace), self.overflow_head(trace)
            return self.digit_head(h), self.overflow_head(h[:, -1])

    ck=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    model=ColumnSolver()
    model.load_state_dict(ck['model_state_dict'],strict=True)
    model.to(device).eval().requires_grad_(False)
    old=prior_operands()
    blocked=old.copy()
    rng=random.Random(AUDIT_SEED)
    groups={k:generate(k,n,rng,blocked) for k,n in
            [('uniform',100000),('long_carry',9000),('both_end_zero',5000)]}
    numbers={v for pairs in groups.values() for pair in pairs for v in pair}
    if old.intersection(numbers) or len(numbers)!=228000:
        raise RuntimeError('Operand overlap detected. Aborting before scoring.')
    print('Verified 228,000 distinct test operands. No overlap with reconstructed training or prior split operands.')
    folder=Path('runs')/datetime.now(timezone.utc).strftime('unseen_%Y%m%dT%H%M%S_%fZ')
    folder.mkdir(parents=True,exist_ok=False)
    report=dict(seed=AUDIT_SEED,torch=str(torch.__version__),device=str(device),hardware=hw,
                checkpoint_sha256=CKPT,training_pairs=93968,prior_operands=len(old),groups={})
    with torch.inference_mode(), (folder/'predictions.csv').open('x',newline='') as f:
        out=csv.writer(f)
        out.writerow(['group','a','b','prediction','expected','correct'])
        for name,pairs in groups.items():
            report['groups'][name]=score(model,pairs,device,out,name)
    report['all_correct']=all(r['whole_errors']==0 for r in report['groups'].values())
    (folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS' if report['all_correct'] else 'ERRORS FOUND', '| Reserved tests unscored |',folder/'summary.json')
    print('Repeated runs use the same examples. Keep these pairs out of controller training.')


if __name__=='__main__':
    main()

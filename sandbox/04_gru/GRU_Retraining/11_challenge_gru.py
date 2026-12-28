"""Read-only whole-answer challenge. Place beside 10_train_gru.py.
Uses training, development and generated diagnostic pairs. Never scores reserved test pairs.
The extra generated sets are diagnostics, not pre-registered tests.
"""
import argparse
import hashlib
import json
import random
import runpy
from pathlib import Path

import torch

W = 16
BASE = 10**W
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


@torch.inference_mode()
def assess(model, pairs, device, source):
    # Give the model ONLY the encoded digits. Compare the whole decoded answer
    # to integer addition. Record the affected positions and a few examples.
    errors = [0]*(W+1)
    misses, examples = 0, []
    worst = float('inf')
    for pos in range(0, len(pairs), 256):
        batch = pairs[pos:pos+256]
        x,d,c = source['make_batch'](batch)
        scores, carry = model(x.to(device))
        scores,carry = scores.cpu(),carry.cpu()
        if not (scores.isfinite().all() and carry.isfinite().all()):
            raise ValueError("Nonfinite model output")
        pred = scores.argmax(-1)
        bit = carry.argmax(-1)
        truth = d[:,-1]
        digit_bad = pred != truth
        bad = torch.cat([digit_bad, (bit!=c[:,-1,-1])[:,None]],1)
        errors = [u+v for u,v in zip(errors,bad.sum(0).tolist())]
        for logits, y in ((scores,truth),(carry,c[:,-1,-1])):
            y = y.unsqueeze(-1)
            true_score = logits.gather(-1,y)
            other = logits.scatter(-1,y,-torch.inf).amax(-1,keepdim=True)
            worst = min(worst, (true_score-other).amin().item())
        total = (pred * (10**torch.arange(W))).sum(1) + bit*BASE
        target = torch.tensor([a+b for a,b in batch])
        if not torch.equal(total.ne(target),bad.any(1)):
            raise AssertionError("Mismatch between integer check and digit labels")
        ids = total.ne(target).nonzero().flatten()
        misses += len(ids)
        for i in ids[:max(0,4-len(examples))].tolist():
            a,b = batch[i]
            examples.append(dict(a=a,b=b,predicted=int(total[i]),expected=a+b))
    return dict(correct=len(pairs)-misses, count=len(pairs), errors_units_through_overflow=errors,
                min_true_margin=worst, first_errors=examples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--json',type=Path,help='Optional new output path. Never overwrites.')
    args = p.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    source = runpy.run_path(str(Path(__file__).with_name('10_train_gru.py')))
    saved = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if 'readout_calibration' in saved:
        p.error('Use the unmodified training checkpoint for this experiment.')
    for key in ['width','hidden','data_seed']:
        if source[key.upper()] != saved['config'][key]:
            p.error('Trainer mismatch: '+key)
    model = source['ColumnSolver']()
    model.load_state_dict(saved['model_state_dict'],strict=True)
    model.to(device).eval()
    splits = source['make_splits']()
    report = dict(epoch=saved['epoch'], seed=saved['config']['seed'], probe_seed=PROBE_SEED,
                  torch=str(torch.__version__),device=str(device),
                  sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),metrics={})
    print('Epoch',saved['epoch'],'device',device,'probe seed',PROBE_SEED)
    for name,pairs in [(k,splits[k]) for k in ('natural_dev','stress_dev','train')] + list(probe_sets(splits)):
        r=assess(model,pairs,device,source)
        report['metrics'][name] = r
        print(f"{name}: {r['correct']}/{r['count']} | minimum true logit margin {r['min_true_margin']:.6f}",flush=True)
        if r['first_errors']:
            print(r['first_errors'][0],flush=True)
    if args.json:
        with args.json.open('x') as f:
            json.dump(report,f,indent=2)
    print('No held-out test scores. Some structured diagnostics overlap. No proof for all 16-digit inputs.')


if __name__ == '__main__':
    main()

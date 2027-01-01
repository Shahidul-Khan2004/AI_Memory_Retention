"""Experiment 24. Frozen 16-column GRU, longer rollouts and wider inputs.

python 24_length_stability.py gru_long_carry.pt --device cuda
Requires Python 3.10+ and PyTorch 2.1+. No imports from other experiments.
Development diagnostics only. No training, replay, or reserved-test evaluation.
The same seed reproduces the same inputs. Deliberate challenge cases can overlap
earlier diagnostics. Each trajectory starts at zero and runs uninterrupted.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

CHECKPOINT = "c6960cc030059428362bde3b1af9eb3e1cff9882c42f90de92a7575d96dacdca"
PLAN = {16: (16, 32, 64, 128), 32: (16, 32), 64: (64,), 128: (128,)}


def groups(width, seed, samples, challenges):
    # Strings keep leading zeroes. Python ints can represent the full reference sum.
    rng = random.Random(seed + width)
    def decimal():
        return str(rng.randrange(10**width)).zfill(width)
    yield "random", [(decimal(), decimal()) for _ in range(samples)]
    yield "both_end_zero", [(decimal()[:-1]+"0", decimal()[:-1]+"0")
                            for _ in range(challenges)]
    yield "repeated", [(str(i)*width, str(j)*width)
                       for i in range(10) for j in range(10)]
    # Each matched pair differs in only the units digit of A. All other
    # columns sum to 9 before an incoming carry. The overflow must flip.
    chains, controls = [], []
    for i in range(challenges):
        a = "9" * width if i == 0 else decimal()[:-1] + str(rng.randrange(1, 10))
        b = str(10**width - int(a)).zfill(width)
        chains.append((a, b))
        controls.append((str(int(a)-1).zfill(width), b))
    yield "full_carry", chains
    yield "no_carry", controls


def encode(a, b):
    # Input shape per sample [width, 2]. Targets are units first, overflow last.
    x = [[int(u), int(v)] for u, v in zip(a[::-1], b[::-1])]
    y = [int(c) for c in str(int(a)+int(b)).zfill(len(a)+1)[::-1]]
    return x, y


def number(digits):
    return ''.join(map(str, reversed(digits))).lstrip('0') or '0'


def transitions(values, start=1):
    """First adjacent correct->wrong and wrong->correct, destination round >= start."""
    loss = gain = None
    for r in range(max(2, start), len(values)+1):
        before, after = values[r-2:r]
        if before and not after and loss is None:
            loss = r
        if not before and after and gain is None:
            gain = r
    return loss, gain


def load_solver(path, device, torch):
    nn = torch.nn
    model = nn.Module()
    model.cell = nn.GRUCell(52, 32)
    model.digit_head = nn.Linear(32, 10)
    model.overflow_head = nn.Linear(32, 2)
    cfg = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(cfg['model_state_dict'], strict=True)
    assert sum(p.numel() for p in model.parameters()) == 8652
    return model.to(device).eval().requires_grad_(False)


def rollout(model, part, width, checkpoints, device, torch):
    F = torch.nn.functional
    inputs, targets = zip(*(encode(a,b) for a,b in part))
    x = F.one_hot(torch.tensor(inputs, device=device), 10).flatten(2).float()
    y = torch.tensor(targets, device=device)
    h = x.new_zeros(len(part), width, 32)
    history, snapshots = [], {}
    finite = torch.ones((), dtype=torch.bool, device=device)
    for r in range(1, max(checkpoints)+1):
        # Synchronous update. Only the previous round can send a message.
        msg = F.pad(h[:, :-1], (0, 0, 1, 0))
        features = torch.cat((x, msg), -1).reshape(-1, 52)
        h = model.cell(features, h.reshape(-1, 32)).reshape(len(part), width, 32)
        digits = model.digit_head(h)
        overflow = model.overflow_head(h[:, -1])
        finite &= torch.isfinite(digits).all() & torch.isfinite(overflow).all()
        pred = torch.cat((digits.argmax(-1), overflow.argmax(-1, keepdim=True)), 1)
        history.append((pred == y).all(dim=1))
        if r == 16:
            reference = h.clone()
        if r in checkpoints:
            def margin(z, label):
                col = label.unsqueeze(-1)
                true = z.gather(-1, col).squeeze(-1)
                other = z.scatter(-1, col, -torch.inf).amax(-1)
                return true - other
            drift = (h - reference).norm(dim=-1).mean(1)
            digit_gap = margin(digits, y[:, :-1]).amin(-1)
            bit_gap = margin(overflow, y[:, -1])
            snapshots[r] = (pred, drift, digit_gap, bit_gap)
    if not finite.item():
        raise RuntimeError('Non-finite logits detected')
    return (torch.stack(history, 1).tolist(),
            {r: list(zip(*(v.tolist() for v in data))) for r, data in snapshots.items()})


def audit(model, width, name, pairs, args, torch, writer):
    marks = PLAN[width]
    totals = {r: dict(whole=0, bad=[0]*(width+1), l2=0., digit_gap=float('inf'),
                      bit_gap=float('inf'), lost=0, gained=0, examples=[]) for r in marks}
    by_round = [0]*max(marks)
    drops, gains = [0]*max(marks), [0]*max(marks)
    for offset in range(0, len(pairs), args.batch):
        part = pairs[offset:offset+args.batch]
        history, snapshots = rollout(model, part, width, marks, args.device, torch)
        for i, ((a,b), ok) in enumerate(zip(part, history)):
            loss, gain = transitions(ok)
            late_loss, late_gain = transitions(ok, 17)
            for k, correct in enumerate(ok):
                by_round[k] += int(correct)
                if k:
                    drops[k] += int(ok[k-1] and not correct)
                    gains[k] += int(not ok[k-1] and correct)
            expected = str(int(a)+int(b))
            row = [width, name, offset+i, a, b, expected, loss, gain, late_loss, late_gain,
                   ''.join('1' if v else '0' for v in ok)]
            truth = encode(a,b)[1]
            for r, counters in totals.items():
                pred, drift, dg, bg = snapshots[r][i]
                got = number(pred)
                assert (got == expected) == ok[r-1]
                wrong = [j for j, (u,v) in enumerate(zip(pred, truth)) if u != v]
                counters['whole'] += int(ok[r-1])
                for j in wrong:
                    counters['bad'][j] += 1
                counters['l2'] += drift
                counters['digit_gap'] = min(counters['digit_gap'], dg)
                counters['bit_gap'] = min(counters['bit_gap'], bg)
                counters['lost'] += int(ok[15] and not ok[r-1])
                counters['gained'] += int(not ok[15] and ok[r-1])
                if wrong and len(counters['examples']) < 3:
                    counters['examples'].append(dict(index=offset+i, a=a, b=b, got=got,
                                                    expected=expected, wrong_indices=wrong))
                writer.writerow(row + [r, got, int(ok[r-1]), drift, dg, bg])
    n = len(pairs)
    for r, c in totals.items():
        c['mean_l2_from_r16'] = c.pop('l2') / n
        c['digit_accuracy'] = 1 - sum(c['bad'][:-1])/(n*width)
        c['overflow_accuracy'] = 1 - c['bad'][-1]/n
        c['whole_accuracy'] = c['whole']/n
        print(f"{width:3} {r:3} {name:14} {c['whole']:5}/{n:<5} "
              f"{c['digit_accuracy']:9.4%} {c['overflow_accuracy']:8.3%} "
              f"{c['lost']:5} {c['gained']:5} {c['mean_l2_from_r16']:8.4f} "
              f"{min(c['digit_gap'],c['bit_gap']):9.4f}", flush=True)
    return dict(count=n, checkpoints=totals, whole_correct_by_round=by_round,
                correct_to_wrong_by_round=drops, wrong_to_correct_by_round=gains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, nargs='?', default=Path('gru_long_carry.pt'))
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--seed', type=int, default=20270102)
    parser.add_argument('--samples', type=int, default=2000, help='random sums per width')
    parser.add_argument('--challenges', type=int, default=256, help='rows per challenge except repeated')
    parser.add_argument('--batch', type=int, default=128)
    args = parser.parse_args()
    if min(args.samples, args.challenges, args.batch) < 1:
        parser.error('Counts and batch size must be positive.')
    if not args.checkpoint.is_file() or hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT:
        parser.error('Expected the original gru_long_carry.pt from GRU_Retraining.')
    import torch
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Use --device cpu only if intended.')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    model = load_solver(args.checkpoint, args.device, torch)
    hardware = torch.cuda.get_device_name(0) if args.device == 'cuda' else 'CPU'
    folder = Path('runs') / datetime.now(timezone.utc).strftime('length_%Y%m%dT%H%M%S_%fZ')
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(torch=str(torch.__version__), hardware=hardware, seed=args.seed,
                  checkpoint_sha256=CHECKPOINT, batch=args.batch, widths={},
                  notes=['Development only. Some probes can repeat across experiments.',
                         'bad uses units first, overflow last. Gaps are true minus best alternative.',
                         'lost and gained compare each checkpoint directly with round 16.',
                         'Transition arrays start at round 1, whose transition count is zero.',
                         'Drift is mean per-column L2 distance from round 16 on the same inputs.'])
    print(f'Frozen solver | {hardware} | torch {torch.__version__} | seed {args.seed}')
    print('Lost/gain compare whole answers with R16. L2 is relative to R16.')
    print('  W   R group                whole    digits overflow  lost  gain       L2    minGap')
    with torch.inference_mode(), (folder/'cases.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['width','group','index','a','b','expected','first_correct_to_wrong',
                         'first_wrong_to_correct','first_drop_after_16','first_gain_after_16',
                         'whole_correct_bits_full_rollout_from_r1','round','prediction','correct',
                         'mean_column_l2_from_r16','min_digit_margin','overflow_margin'])
        for width in PLAN:
            results = {}
            for name, pairs in groups(width, args.seed, args.samples, args.challenges):
                results[name] = audit(model, width, name, pairs, args, torch, writer)
            report['widths'][width] = results
    (folder/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Saved', folder/'summary.json', 'and cases.csv. Read operand columns as text.')
    print('Use the same index to compare full_carry with no_carry. No training or reserved test scoring.')


if __name__ == '__main__':
    main()

"""Experiment 25B. Offline conditional reuse labels, using Experiment 25A.
Place beside 25_reuse_labels.py. Example from GRU_Retraining:
python 25b_conditional_reuse.py gru_long_carry.pt --device cuda --trials runs/reuse25_.../trials.csv

This teacher sees the true sum. No training, inference policy, or timing.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import runpy

import torch
from torch import nn

base = runpy.run_path(str(Path(__file__).with_name('25_reuse_labels.py')))
W, H, CASES = base['W'], base['H'], base['CASES']
encode, decode = base['encode'], base['decode']
dense, replay, measured = base['dense'], base['replay'], base['measured']
# Each edit is in the units column. Follow rounds, then units to higher places.
ORDER = [(r, j) for r in range(1, W+1) for j in range(r)]


def read_alone(path):
    """Verify the four edits and read the labels only for comparison."""
    cases = {name: (old, new) for name, old, new in CASES}
    labels = {name: {} for name in cases}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            name = row['case']
            old, new = cases[name]
            pair = tuple(int(row[k]) for k in ('old_a','old_b','new_a','new_b'))
            key = int(row['round']), int(row['column_units_first'])
            bit = int(row['safe_alone'])
            if (pair != old+new or key in labels[name] or int(row['truth']) != sum(new)
                    or int(row['fresh']) != sum(new) or int(row['gru_rows']) != len(ORDER)-1
                    or bit != int(int(row['copied_answer']) == sum(new))):
                raise ValueError(f'Unexpected 25A row for {name} {key}')
            labels[name][key] = bit
    if any(set(d) != set(ORDER) for d in labels.values()):
        raise ValueError('Expected all 136 single-copy labels for each 25A case.')
    return labels


def teach(evaluate, truth):
    """Invariant: the accepted copies plus normal execution elsewhere give truth."""
    accepted = set()
    decisions = []
    for key in ORDER:
        # Evaluate the final answer, including the effects of all earlier choices.
        # A failed trial is discarded. The next trial starts from a clean replay.
        answer, rows = evaluate(accepted | {key})
        safe = int(answer == truth)
        decisions.append((key, len(accepted), answer, rows, safe))
        if safe:
            accepted.add(key)
    return accepted, decisions


def diagnose(model, case, labels, device, writer):
    name, old, new = case
    x_old, x_new = encode(old, device), encode(new, device)
    cache = dense(model, x_old)
    fresh = dense(model, x_new)
    truth = sum(new)
    if decode(model, cache[-1]) != sum(old) or decode(model, fresh[-1]) != truth:
        raise RuntimeError(f'{name}: incorrect frozen solve, stop before labeling.')
    exact, n = measured(model, replay, x_new, cache, set())
    if n != len(ORDER) or decode(model, exact[-1]) != truth:
        raise RuntimeError('Deterministic replay baseline failed.')
    torch.testing.assert_close(exact, fresh, rtol=0, atol=1e-5)

    def evaluate(copies):
        # 25A restarts from zero every time. No rejected trial's state is retained.
        trace, rows = measured(model, replay, x_new, cache, copies)
        if rows != len(ORDER) - len(copies):
            raise RuntimeError('Unexpected GRU row count.')
        return decode(model, trace[-1]), rows

    accepted, decisions = teach(evaluate, truth)
    final, rows = evaluate(accepted)
    if final != truth:
        raise RuntimeError('Final independent replay failed. Check reproducibility.')
    # 25A labels are never provided to teach().
    joint, joint_rows = evaluate({key for key, v in labels.items() if v})
    blocked, unlocked = [], []
    for (r,j), count, answer, cost, bit in decisions:
        solo = labels[r,j]
        if solo and not bit:
            blocked.append((r,j,count,answer))
        if not solo and bit:
            unlocked.append((r,j))
        writer.writerow([name, r, j, count, solo, bit, answer, truth, cost])
    print(f'\n{name} | truth {truth}')
    print(f'  25A together: {joint} ({joint_rows} rows) | 25B final: {final} ({rows} rows)')
    print(f'  Alone -> conditional: 1 to 0 = {len(blocked)} | 0 to 1 = {len(unlocked)}')
    print(f'  Offline search: {len(decisions)} trials, {sum(d[3] for d in decisions)} GRU rows, excluding audits')
    if blocked:
        r, j, count, answer = blocked[0]
        print(f'  First 1 to 0: R{r:02d} C{j:02d} after {count} copies. Trying it gives {answer}.')
        # Additional backtracking probe: undo one earlier decision at a time,
        # newest first. Do not let the probe alter the teacher's choices.
        prior = [key for key in ORDER if key < (r,j) and key in accepted]
        failing = set(prior) | {(r,j)}
        if evaluate({(r,j)})[0] != truth or evaluate(failing)[0] != answer:
            raise RuntimeError('Could not reproduce the label change.')
        for i, candidate in enumerate(reversed(prior), start=1):
            if evaluate(failing - {candidate})[0] == truth:
                print(f'  Keeping it and undoing R{candidate[0]:02d} C{candidate[1]:02d} restores truth (probe {i}).')
                break
        else:
            print('  No single earlier undo restored this trial. Dropping the new copy works.')
    # Inputs available just before the round-2 tens update in an otherwise exact run.
    # Include both digit encodings, cached and current R1 neighbors and the cached R2 tens.
    return torch.cat([x_old[1], x_new[1], cache[0,0], cache[0,1],
                      exact[0,0], exact[0,1], cache[1,1]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--trials', type=Path, required=True, help='25A trials.csv')
    args = p.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != base['SHA']:
        p.error('Expected the same unmodified gru_long_carry.pt as Experiment 25A.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable. Use --device cpu for an explicit CPU run.')
    labels = read_alone(args.trials)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    model = nn.Module()
    model.cell = nn.GRUCell(20 + H, H)
    model.digit_head = nn.Linear(H, 10)
    model.overflow_head = nn.Linear(H, 2)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.to(device).eval().requires_grad_(False)
    hw = torch.cuda.get_device_name(0) if args.device == 'cuda' else 'CPU'
    folder = Path('runs') / datetime.now(timezone.utc).strftime('reuse25b_%Y%m%dT%H%M%S_%fZ')
    folder.mkdir(parents=True, exist_ok=False)
    print(f'25B | {hw} | torch {torch.__version__} | frozen GRU | columns start at 0')
    with torch.inference_mode(), (folder/'conditional.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['case','round','column','previous_copies','safe_alone',
                         'safe_given_previous','trial_answer','truth','trial_gru_rows'])
        local = {c[0]: diagnose(model, c, labels[c[0]], device, writer) for c in CASES}
        diff = (local['cascade']-local['overflow']).abs().max().item()
        print(f'\nR02 tens, cascade vs overflow: max local input difference {diff:.3g}')
        print('25A safe_alone labels:', labels['cascade'][2,1], labels['overflow'][2,1])
    print('Saved', folder/'conditional.csv')
    print('Final rows exclude search and audits. Offline labels only. No inference speed claim.')


if __name__ == '__main__':
    main()

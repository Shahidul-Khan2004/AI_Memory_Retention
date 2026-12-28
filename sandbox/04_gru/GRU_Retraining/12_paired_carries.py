"""One-digit edits toggling a carry through 15 columns. Use with 10_train_gru.py and 11_challenge_gru.py."""
from pathlib import Path
import argparse
import json
import runpy
import random
import torch

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    m = runpy.run_path(str(Path(__file__).with_name('10_train_gru.py')))
    assess = runpy.run_path(str(Path(__file__).with_name('11_challenge_gru.py')))['assess']
    model = m['ColumnSolver']()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model_state_dict'])
    model.to(args.device).eval()
    rng = random.Random(2731)
    used = {tuple(sorted(pair)) for pairs in m['make_splits']().values() for pair in pairs}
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
    print('Epoch', saved['epoch'], 'on', args.device, 'seed 2731')
    for group, pairs in [('before',before), ('after',after)]:
        print(group, json.dumps(assess(model,pairs,args.device,m)))
    print('Both sides run from scratch. No learned policy or test scores.')

if __name__=='__main__':
    main()

"""Fresh diagnostic with no use of the official test sets. Run beside 10, 11 and 14."""
import argparse
from pathlib import Path
import random
import runpy
import json
import torch

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    def source(name):
        return runpy.run_path(str(Path(__file__).with_name(name)))
    m = source('10_train_gru.py')
    probes = source('11_challenge_gru.py')
    aug = source('14_diverse_training.py')
    model = m['ColumnSolver']()
    ck = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model_state_dict'])
    model.to(args.device).eval()
    splits = m['make_splits']()
    used = {tuple(sorted(p)) for group in splits.values() for p in group}
    for _, group in probes['probe_sets'](splits):
        used.update(tuple(sorted(p)) for p in group)
    train_rng = random.Random(aug['SEED'])
    for _ in range(aug['EPOCHS']):
        aug['draw'](train_rng,used)
    rng = random.Random(886139)
    def generate(suffix=None):
        while True:
            if suffix is None:
                a,b = rng.randrange(10**16),rng.randrange(10**16)
            else:
                a,b = [rng.randrange(10**13)*1000+tail for tail in suffix]
            key = tuple(sorted((a,b)))
            if key not in used and a+b not in (10**16-1,10**16):
                used.add(key)
                return (a,b)
    # All 10,000 ordered pairs of two-digit blocks in columns 1 and 2
    # with both possible incoming carries, one concrete context per combination.
    blocks = [generate((10*a+u,10*b+v)) for a in range(100) for b in range(100)
              for u,v in ((0,0),(9,1))]
    print('Checkpoint epoch',ck['epoch'],'seed 886139',args.device)
    for name,pairs in [('two_columns',blocks), ('random',[generate() for _ in range(50000)])]:
        print(name,json.dumps(probes['assess'](model,pairs,args.device,m)),flush=True)

if __name__=='__main__':
    main()

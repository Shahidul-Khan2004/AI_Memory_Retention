"""Follow-up diagnostic. Check both sides of a fresh single-digit edit with dense solves."""
from pathlib import Path
import argparse
import json
import random
import runpy
import torch

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args()
    torch.set_num_threads(2)
    def get(name):
        return runpy.run_path(str(Path(__file__).with_name(name)))
    m,probes,aug=map(get,['10_train_gru.py','11_challenge_gru.py','14_diverse_training.py'])
    s=m['make_splits']()
    used={tuple(sorted(p)) for group in s.values() for p in group}
    for _,group in probes['probe_sets'](s):
        used.update(tuple(sorted(p)) for p in group)
    rng=random.Random(aug['SEED'])
    for _ in range(aug['EPOCHS']):
        aug['draw'](rng,used)
    # The 15_independent_check diagnostics can be reconstructed by intercepting
    # neither weights nor labels. Only pair identities are needed for exclusion.
    prev=random.Random(886139)
    for suffix in [(10*a+u,10*b+v) for a in range(100) for b in range(100)
                   for u,v in ((0,0),(9,1))]+[None]*50000:
        while True:
            a,b=([prev.randrange(10**13)*1000+t for t in suffix] if suffix is not None else
                 (prev.randrange(10**16),prev.randrange(10**16)))
            k=tuple(sorted((a,b)))
            if k not in used and a+b not in (10**16-1,10**16):
                used.add(k)
                break
    before,after=[],[]
    rng=random.Random(707701)
    while len(before)<16384:
        pair=(rng.randrange(10**16),rng.randrange(10**16))
        ed=list(pair)
        j=rng.randrange(2)
        base=10**(len(before)%16)
        d=ed[j]//base%10
        ed[j]+=((d+rng.randrange(1,10))%10-d)*base
        if any(tuple(sorted(v)) in used or sum(v) in (10**16-1,10**16) for v in (pair,ed)):
            continue
        used.update(tuple(sorted(v)) for v in (pair,ed))
        before.append(pair)
        after.append(tuple(ed))
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=m['ColumnSolver']()
    model.load_state_dict(ck['model_state_dict'])
    model.to(args.device).eval()
    print('Seed 707701. 1,024 edits per position. Dense solves. No cache or controller.')
    for label,pairs in [('before',before),('after',after)]:
        print(label,json.dumps(probes['assess'](model,pairs,args.device,m)),flush=True)

if __name__=='__main__':
    main()

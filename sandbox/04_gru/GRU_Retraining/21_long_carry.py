"""A regularized margin fit on the original plus diverse and long carry training pools.
Use with 10_train_gru.py, 11_challenge_gru.py, 14_diverse_training.py.
"""
import argparse
import csv
import random
import runpy
from pathlib import Path
import torch
from torch import nn

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    def get(name):
        return runpy.run_path(str(Path(__file__).with_name(name)))
    m,probes,aug = map(get,['10_train_gru.py','11_challenge_gru.py','14_diverse_training.py'])
    s = m['make_splits']()
    used = {tuple(sorted(p)) for group in s.values() for p in group}
    for _, group in probes['probe_sets'](s):
        used.update(tuple(sorted(p)) for p in group)
    rng = random.Random(aug['SEED'])
    pairs = list(s['train'])
    for _ in range(aug['EPOCHS']):
        pairs.extend(aug['draw'](rng,used))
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
    cfg = torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    if 'readout_calibration' in cfg or cfg['config']['data_seed']!=m['DATA_SEED']:
        raise ValueError('Incompatible checkpoint')
    model = m['ColumnSolver']()
    model.load_state_dict(cfg['model_state_dict'])
    model.requires_grad_(False).eval()
    head = model.digit_head
    model.digit_head = nn.Identity()
    args.out.mkdir(exist_ok=False,parents=True)
    # Frozen feature extraction. Only labels generated from training pairs enter fitting.
    features,labels=[],[]
    with torch.no_grad():
        for i in range(0,len(pairs),256):
            x,d,c = m['make_batch'](pairs[i:i+256])
            h,_ = model(x)
            features.append(h.flatten(0,1))
            labels.append(d[:,-1].flatten())
    x,y = torch.cat(features),torch.cat(labels)
    del features,labels
    model.digit_head = head.requires_grad_(True)
    origin = [v.detach().clone() for v in head.parameters()]
    def margin(features,labels):
        z = head(features)
        return z.gather(1,labels[:,None]).flatten() - z.scatter(1,labels[:,None],-torch.inf).amax(1)
    active = torch.zeros(len(y),dtype=torch.bool)
    with (args.out/'history.csv').open('w',newline='') as f:
        log = csv.writer(f)
        log.writerow(['sweep','active_set','wrong_or_tie','below_margin','min_margin'])
        for sweep in range(11):
            with torch.no_grad():
                gap = margin(x,y)
                old_size = int(active.sum())
                active |= gap < 1.
                row = [sweep,int(active.sum()),int((gap<=0).sum()),int((gap<1.).sum()),float(gap.min())]
                print(*row,flush=True)
                log.writerow(row)
                if old_size == row[1] or sweep==10:
                    break
                xx,yy=x[active],y[active]
            opt=torch.optim.LBFGS(head.parameters(),max_iter=100,line_search_fn='strong_wolfe')
            def closure():
                opt.zero_grad(set_to_none=True)
                penalty = sum((a-b).square().sum() for a,b in zip(head.parameters(),origin))
                loss = torch.relu(1.-margin(xx,yy)).square().sum()+0.01*penalty
                loss.backward()
                return loss
            opt.step(closure)
    for key,value in model.state_dict().items():
        if not key.startswith('digit_head.'):
            assert torch.equal(value,cfg['model_state_dict'][key])
    n,t=[m['evaluate'](model,m['make_batch'](s[k]),128) for k in ('natural_dev','stress_dev')]
    print(n,t)
    config = dict(cfg['config'],digit_head_training='squared margin 1, L2 distance coefficient 0.01, LBFGS',
                  head_pairs=len(pairs),long_carry_seed=102487,extra_data_seed=aug['SEED'],device='cpu',torch_version=str(torch.__version__))
    torch.save(dict(config=config,epoch=cfg['epoch'],model_state_dict=model.state_dict(),
                    natural_dev=n,stress_dev=t),args.out/'gru_long_carry.pt')
if __name__=='__main__':
    main()

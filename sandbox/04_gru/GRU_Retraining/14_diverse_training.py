"""Fixed continuation on fresh random and carry-rich inputs. No probe labels used for fitting."""
import argparse
import csv
import random
import runpy
from pathlib import Path
import torch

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

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    m = runpy.run_path(str(Path(__file__).with_name('10_train_gru.py')))
    source = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if 'readout_calibration' in source or source['config']['data_seed'] != m['DATA_SEED']:
        raise ValueError("Use matching uncalibrated weights.")
    model = m['ColumnSolver']()
    model.load_state_dict(source['model_state_dict'])
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(),lr=0.0003)
    rng = random.Random(SEED)
    splits = m['make_splits']()
    used = {tuple(sorted(p)) for group in splits.values() for p in group}
    for _, group in runpy.run_path(str(Path(__file__).with_name('11_challenge_gru.py')))['probe_sets'](splits):
        used.update(tuple(sorted(p)) for p in group)
    # Paired edit diagnostics sum to 10^16-1 or 10^16. Check disjointness below.
    dev = [tuple(v.to(args.device) for v in m['make_batch'](splits[k])) for k in ('natural_dev','stress_dev')]
    args.out.mkdir(exist_ok=False,parents=True)
    config = dict(source['config'], start_epoch=source['epoch'], optimizer_reset=True,
                  extra_data_seed=SEED, extra_epochs=EPOCHS, extra_per_epoch=8192,
                  extra_schedule=[0.0003]*5+[0.0001]*3, device=args.device,
                  torch_version=str(torch.__version__), selection='fixed final continuation epoch')
    with (args.out/'history.csv').open('w',newline='') as f:
        write = csv.writer(f)
        write.writerow(['extra_epoch','lr','train_objective','natural_correct','stress_correct','natural_loss','stress_loss'])
        for ep,lr in enumerate(config['extra_schedule'],1):
            for g in optimizer.param_groups:
                g['lr'] = lr
            pairs = draw(rng,used)
            assert all(a+b not in (10**16-1,10**16) for a,b in pairs)
            batch = [v.to(args.device) for v in m['make_batch'](pairs)]
            model.train()
            avg = 0.
            for start in range(0,8192,128):
                optimizer.zero_grad(set_to_none=True)
                loss = m['training_loss'](model,*(v[start:start+128] for v in batch),rounds=16)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                avg += loss.item()/64
            n,s = [m['evaluate'](model,ds,128) for ds in dev]
            row = [ep,lr,avg,n['correct'],s['correct'],n['loss'],s['loss']]
            print(*row,flush=True)
            write.writerow(row)
            f.flush()
    torch.save(dict(model_state_dict=model.state_dict(),config=config,epoch=source['epoch']+EPOCHS,
                    natural_dev=n,stress_dev=s),args.out/'diverse.pt')

if __name__ == '__main__':
    main()

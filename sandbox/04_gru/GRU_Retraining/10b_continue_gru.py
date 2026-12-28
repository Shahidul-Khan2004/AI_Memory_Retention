"""Control experiment. Continue from an uncalibrated solver with a fresh Adam.
Place beside 10_train_gru.py. The original checkpoint does not store Adam state.
"""
import argparse
import csv
from pathlib import Path
import runpy

import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('directory',type=Path,help="A new directory for this run.")
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args=p.parse_args()
    device=torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    m=runpy.run_path(str(Path(__file__).with_name('10_train_gru.py')))
    original=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    if 'readout_calibration' in original:
        raise ValueError('Use the uncalibrated checkpoint.')
    if original["config"]["data_seed"]!=m['DATA_SEED']:
        raise ValueError('Incompatible split seed.')
    model=m['ColumnSolver']()
    model.load_state_dict(original['model_state_dict'])
    model.to(device)
    opt=torch.optim.Adam(model.parameters(),lr=0.0005)
    shuf=torch.Generator().manual_seed(m['DATA_SEED']+2)
    sp=m['make_splits']()
    def batch(key):
        return tuple(t.to(device) for t in m['make_batch'](sp[key]))
    x,d,c=batch('train')
    data=[batch(k) for k in ['natural_dev','stress_dev']]
    args.directory.mkdir(exist_ok=False,parents=True)
    config=dict(original['config'], lr=0.0005, device=args.device, threads=2,
        torch_version=str(torch.__version__), batch_size=128, epochs=8, seed=42,
        start_epoch=original['epoch'], optimizer_reset=True, shuffle_seed=m['DATA_SEED']+2)
    streak=0
    with (args.directory/'history.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['extra_epoch','natural_correct','stress_correct','natural_loss','stress_loss'])
        for ep in range(9):
            if ep:
                model.train()
                for ids in torch.randperm(len(x),generator=shuf).split(128):
                    opt.zero_grad(set_to_none=True)
                    loss=m['training_loss'](model,x[ids],d[ids],c[ids],16)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
            n,s=(m['evaluate'](model,ds,128) for ds in data)
            print(ep,n['correct'],s['correct'],n['loss'],s['loss'],flush=True)
            out.writerow([ep,n['correct'],s['correct'],n['loss'],s['loss']])
            if not ep:
                continue
            streak=streak+1 if n['whole']==s['whole']==1.0 else 0
            if streak==3:
                torch.save(dict(model_state_dict=model.state_dict(),epoch=original['epoch']+ep,
                       config=config,natural_dev=n,stress_dev=s),args.directory/'continued.pt')
                print('Saved after three consecutive perfect development checks.')
                return
    print('No qualifying checkpoint in eight additional epochs.')

if __name__=='__main__':
    main()

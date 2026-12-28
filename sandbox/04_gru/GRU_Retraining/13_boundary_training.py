"""Additional experiment. Fine-tune all weights with explicit units-place supervision.
Use the original unadjusted checkpoint and the same 10,000 training pairs.
No code path at inference distinguishes any particular digit pair.
"""
from pathlib import Path
import csv
import runpy
import argparse
import torch

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path, help="A new output folder.")
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = p.parse_args()
    m = runpy.run_path(str(Path(__file__).with_name('10_train_gru.py')))
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = torch.device(args.device)
    orig = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "readout_calibration" in orig or orig['config']['data_seed'] != m['DATA_SEED']:
        raise ValueError("Requires the original uncalibrated run with matching splits.")
    model = m["ColumnSolver"]()
    model.load_state_dict(orig["model_state_dict"])
    model.to(device)
    opt = torch.optim.Adam(model.parameters(),lr=0.00025)
    splits = m['make_splits']()
    def get(name):
        return tuple(v.to(device) for v in m['make_batch'](splits[name]))
    train, natural, stress = [get(k) for k in ("train","natural_dev","stress_dev")]
    x,d,c = train
    rng = torch.Generator().manual_seed(m['DATA_SEED']+2)
    args.out.mkdir(exist_ok=False,parents=True)
    cfg = dict(orig['config'], device=args.device, threads=2, batch_size=128,
               torch_version=str(torch.__version__), lr=0.00025, epochs=10, optimizer_reset=True,
               start_epoch=orig['epoch'], shuffle_seed=m['DATA_SEED']+2, units_extra_ce=0.25)
    ce = m['ce']
    streak = 0
    with (args.out/"history.csv").open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['extra_epoch','natural_correct','stress_correct','natural_loss','stress_loss'])
        for epoch in range(1,11):
            model.train()
            for ids in torch.randperm(len(x),generator=rng).split(128):
                opt.zero_grad(set_to_none=True)
                scores, carry = model(x[ids],all_rounds=True)
                y, bit = d[ids], c[ids]
                loss = ce(scores[:,-1],y[:,-1]) + ce(carry[:,-1,-1],bit[:,-1,-1])
                loss = loss + 0.5*(ce(scores,y)+ce(carry,bit))
                # The units position has a fixed zero message on the incoming edge.
                # Every units combination receives the same extra loss weight.
                loss = loss + 0.25*ce(scores[:,-1,0],y[:,-1,0])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                opt.step()
            n,s = [m['evaluate'](model,b,128) for b in (natural,stress)]
            row = [epoch,n['correct'],s['correct'],n['loss'],s['loss']]
            out.writerow(row)
            f.flush()
            print(*row,flush=True)
            streak = streak+1 if n['whole']==s['whole']==1. else 0
            if streak == 3:
                torch.save(dict(model_state_dict=model.state_dict(),epoch=orig['epoch']+epoch,
                                config=cfg,natural_dev=n,stress_dev=s),args.out/'boundary.pt')
                print("Saved after three consecutive perfect development checks.")
                return
    print("No qualifying checkpoint.")
if __name__ == "__main__":
    main()

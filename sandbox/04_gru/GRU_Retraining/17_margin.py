"""Fine-tune the original 32-to-10 classifier with a uniform multiclass margin loss on frozen GRU features, using training labels only."""
from pathlib import Path
import argparse
import runpy
import csv
import torch
from torch import nn

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    m = runpy.run_path(str(Path(__file__).with_name("10_train_gru.py")))
    orig = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "readout_calibration" in orig or orig["config"]["data_seed"] != m["DATA_SEED"]:
        raise ValueError("Use an unadjusted solver with the same data split.")
    model = m["ColumnSolver"]()
    model.load_state_dict(orig["model_state_dict"])
    model.to(args.device).eval().requires_grad_(False)
    splits = m['make_splits']()
    x,d,_ = m['make_batch'](splits['train'])
    # Identity exposes all final hidden vectors without changing the recurrence.
    model.digit_head = nn.Identity()
    with torch.no_grad():
        features = torch.cat([model(t.to(args.device))[0] for t in x.split(256)])
    features = features.reshape(-1,32)
    labels = d[:,-1].reshape(-1).to(args.device)
    model.digit_head = nn.Linear(32,10).to(args.device)
    head = model.digit_head
    head.load_state_dict({k.removeprefix("digit_head."):v for k,v in orig["model_state_dict"].items()
                          if k.startswith("digit_head.")})
    # Uniform multiclass hinge loss. Update the full classifier using the same
    # margin for every digit in every column. No class-dependent offset.
    opt = torch.optim.SGD(head.parameters(),lr=0.02)
    args.out.mkdir(exist_ok=False,parents=True)
    with (args.out/'margin_history.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['step','train_digit_cross_entropy','train_wrong_digits','below_margin','minimum_margin'])
        for step in range(101):
            opt.zero_grad(set_to_none=True)
            logits = head(features)
            target = logits.gather(1,labels[:,None]).flatten()
            other = logits.scatter(1,labels[:,None],-torch.inf).amax(1)
            margin = target-other
            active = margin<1.
            with torch.no_grad():
                row = [step,m['ce'](logits,labels).item(),int((logits.argmax(-1)!=labels).sum()),
                       int(active.sum()),margin.min().item()]
                print(*row,flush=True)
                out.writerow(row)
            if not active.any() or step==100:
                break
            (1.-margin[active]).mean().backward()
            opt.step()
    for k,v in model.state_dict().items():
        if not k.startswith('digit_head.'):
            assert torch.equal(v.cpu(),orig['model_state_dict'][k])
    n,s = [m['evaluate'](model,tuple(t.to(args.device) for t in m['make_batch'](splits[key])),128)
           for key in ('natural_dev','stress_dev')]
    print(n,s)
    cfg = dict(orig['config'], digit_head_training="multiclass hinge, SGD 0.02, margin 1, mean over active rows",
               head_steps=step, device=args.device, torch_version=str(torch.__version__))
    torch.save(dict(config=cfg,model_state_dict=model.state_dict(),epoch=orig['epoch'],
                    natural_dev=n,stress_dev=s),args.out/'gru_margin.pt')
if __name__ == '__main__':
    main()

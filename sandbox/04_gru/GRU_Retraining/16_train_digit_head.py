"""Train a NEW 32-to-10 classifier on frozen GRU features, using training labels only."""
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
    torch.manual_seed(42)
    model.digit_head = nn.Linear(32,10).to(args.device)
    head = model.digit_head
    # Linearly separable data allow full-batch cross-entropy to approach zero.
    # A fixed small penalty prevents very large, poorly determined coefficients.
    optimizer = torch.optim.LBFGS(head.parameters(),lr=1.,max_iter=10,history_size=30,
                                  line_search_fn='strong_wolfe',tolerance_change=1.e-11)
    def closure():
        optimizer.zero_grad(set_to_none=True)
        objective = m['ce'](head(features),labels) + 1.e-7*head.weight.square().sum()
        objective.backward()
        return objective
    args.out.mkdir(exist_ok=False,parents=True)
    with (args.out/'head_history.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['block','train_digit_cross_entropy','train_wrong_digits'])
        for block in range(1,16):
            optimizer.step(closure)
            with torch.no_grad():
                z = head(features)
                row = [block,m['ce'](z,labels).item(),int((z.argmax(-1)!=labels).sum())]
                print(*row,flush=True)
                out.writerow(row)
    for k,v in model.state_dict().items():
        if not k.startswith('digit_head.'):
            assert torch.equal(v.cpu(),orig['model_state_dict'][k])
    n,s = [m['evaluate'](model,tuple(t.to(args.device) for t in m['make_batch'](splits[key])),128)
           for key in ('natural_dev','stress_dev')]
    print(n,s)
    cfg = dict(orig['config'], digit_head_training="new Linear(32,10), LBFGS, 15 blocks, 10 max iterations/block",
               head_seed=42, head_l2=1.e-7, device=args.device, torch_version=str(torch.__version__))
    torch.save(dict(config=cfg,model_state_dict=model.state_dict(),epoch=orig['epoch'],
                    natural_dev=n,stress_dev=s),args.out/'gru_new_head.pt')
if __name__ == '__main__':
    main()

"""Check the old in-memory adjustment and inspect the discovered carry counterexample."""
import runpy
import torch
import argparse
from pathlib import Path

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    def src(name):
        return runpy.run_path(str(Path(__file__).with_name(name)))
    m=src('10_train_gru.py')
    probes=src('11_challenge_gru.py')
    model=m['ColumnSolver']().eval()
    case=(425430289696273,1574569710303728)
    x,d,c=m['make_batch']([case])
    print(case,'expected',sum(case),'most significant two targets by round',d[0,:,-2:].tolist())
    for name in ('gru_retrained','gru_margin_pool','original_epoch22','temporary_plus_0.6'):
        if name=='temporary_plus_0.6':
            model.digit_head.bias[0].add_(0.6)
        else:
            ck=torch.load(args.directory/(name+'.pt'),weights_only=True,map_location='cpu')
            model.load_state_dict(ck['model_state_dict'])
        z,carry=model(x,all_rounds=True)
        print(name,'most significant digit by round',z[0,:,-1].argmax(-1).tolist())
        print('Penultimate column outgoing carry by round',carry[0,:,-2].argmax(-1).tolist())
        print('Final top column logits for 1 and 2',z[0,-1,-1,1:3].tolist())
    print('Earlier +0.6 comparison only. The original weights on disk are unchanged.')
    for k,pairs in probes['probe_sets'](m['make_splits']()):
        r=probes['assess'](model,pairs,'cpu',m)
        print(k,r['correct'],r['count'],r['first_errors'][:1],flush=True)
if __name__=='__main__':
    main()

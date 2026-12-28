"""Reproduce the earlier +0.6 diagnostic in memory only. Use with the original epoch-22 checkpoint."""
import sys
from pathlib import Path
import runpy
import torch

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    m = runpy.run_path(str(Path(__file__).with_name('10_train_gru.py')))
    ck = torch.load(sys.argv[1],map_location='cpu',weights_only=True)
    net = m['ColumnSolver']()
    net.load_state_dict(ck['model_state_dict'])
    net.eval()
    splits = m['make_splits']()
    for name in ['natural_dev','stress_dev']:
        x,d,c = m['make_batch'](splits[name])
        y = d[:,-1]
        scores,carry = net(x)
        for delta in [0.,0.6]:
            logits = scores.clone()
            logits[:,:,0] += delta
            ok = (logits.argmax(-1)==y).all(1) & (carry.argmax(-1)==c[:,-1,-1])
            ce = -logits.log_softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
            print(name, 'offset',delta,'whole',int(ok.sum()),'of',len(ok),
                  'mean digit CE where true=0',ce[y==0].mean().item(),
                  'where true!=0',ce[y!=0].mean().item(),
                  'final loss including overflow',(ce.mean()+m['ce'](carry,c[:,-1,-1])).item())

if __name__=='__main__':
    main()

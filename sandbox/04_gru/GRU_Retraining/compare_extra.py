"""Check the previous bias change on extra probes. Only a temporary copy is changed."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    args=p.parse_args()
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    ck['model_state_dict']['digit_head.bias'][0]+=0.6
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'temporary.pt'
        torch.save(ck,path)
        for name in ['15_independent_check.py','19_fresh_edits.py']:
            subprocess.run([sys.executable,str(Path(__file__).with_name(name)),str(path)],check=True)
if __name__=='__main__':
    main()

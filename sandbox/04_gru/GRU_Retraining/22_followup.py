"""Fixed post-selection check with new generator seed. Keep official tests sealed."""
from pathlib import Path
import random
import runpy
import torch
import json

def main():
    torch.set_num_threads(2)
    base=Path(__file__).parent
    m=runpy.run_path(str(base/'10_train_gru.py'))
    examine=runpy.run_path(str(base/'11_challenge_gru.py'))['assess']
    model=m['ColumnSolver']()
    ck=torch.load(base/'gru_long_carry.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    used={tuple(sorted(pair)) for v in m['make_splits']().values() for pair in v}
    rng=random.Random(7920491)
    for name,size in [('uniform',16384),('long',8192)]:
        pairs=[]
        while len(pairs)<size:
            a,b=rng.randrange(10**16),rng.randrange(10**16)
            if name=='long':
                length = 8+len(pairs)%9
                start = rng.randrange(17-length)
                for i in range(start,start+length):
                    u=rng.randrange(int(i==start),10)
                    v=rng.randrange(10-u,10) if i==start else 9-u
                    base10=10**i
                    a+=(u-a//base10%10)*base10
                    b+=(v-b//base10%10)*base10
            key=tuple(sorted((a,b)))
            if key not in used:
                used.add(key)
                pairs.append((a,b))
        print(name,json.dumps(examine(model,pairs,'cpu',m)),flush=True)
if __name__=='__main__':
    main()

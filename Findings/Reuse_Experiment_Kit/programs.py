"""Generate a small, flat Boolean register benchmark without a supplied graph.
Python 3.12. Output JSON Lines to stdout. One base program per record.
Examples: python programs.py test 10 > test.jsonl
          python programs.py validate 200 > validate.jsonl
The fields under labels belong only to training supervision and offline scoring.
The previous exact answer is also an oracle control, not model rollout input.
"""
import random, json, sys
def execute(initial,program):
    x=list(initial)
    for op,t,a,b in program:
        va,vb=x[a],x[b]
        x[t]={'AND':va & vb,'OR':va | vb,'XOR':va ^ vb}[op]
    return x
def record(split,index):
    assert split in ['train','validate','test','long']
    rng=random.Random(f'edited-computation/{split}/{index}')
    n=8
    N=32 if split=='long' else rng.choice([8,16])
    ops=['AND','OR','XOR']
    init=[rng.randrange(2) for _ in range(n)]
    P=[[rng.choice(ops),rng.randrange(n),*rng.sample(range(n),2)] for _ in range(N)]
    I=init.copy()
    Q=[r.copy() for r in P]
    if index%2==0:
        j=rng.randrange(n)
        I[j]^=1
        edit=['flip',j]
    else:
        j=rng.randrange(N)
        Q[j][0]=rng.choice([op for op in ops if op!=P[j][0]])
        edit=['replace',j,Q[j][0]]
    old,new=execute(init,P),execute(I,Q)
    # Apply the SAME one-instruction probe to both final states after committing.
    rng2=random.Random(f'future-probe/{split}/{index}')
    U=[rng2.choice(ops),rng2.randrange(n),*rng2.sample(range(n),2)]
    return {'id':f'{split}-{index}','base':[init,P],'edited':[I,Q],'edit':edit,
            'withheld_until_commit':U,
            'labels':{'base':old,'edited':new,'probe':execute(new,[U]),
                      'answer_changed':old!=new}}
if __name__=='__main__':
    split=sys.argv[1] if len(sys.argv)>1 else 'test'
    count=int(sys.argv[2]) if len(sys.argv)>2 else 10
    for j in range(count):print(json.dumps(record(split,j)))

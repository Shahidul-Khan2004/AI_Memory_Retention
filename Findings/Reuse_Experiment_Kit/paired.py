"""Paired validation. Identical base graph, edge, unit edit and horizon for each sign.
Run python paired.py > paired.json after extracting the archive.
"""
import trace_audit as base
from collections import Counter
import random,json
def pair(n, seed, R):
    a=base.make_graph(n,seed)
    edges=base.edges(a)
    u,v,w=random.Random(seed+1).choice([(u,v,w) for u,v,w in edges if w>1])
    x=[0]+[base.INF]*(n-1)
    old=base.trace(edges,x,R)
    if old[-1]!=base.oracle(a): return None
    results=[]
    for direction in [-1,1]:
        a[u][v]=w+direction
        E=base.edges(a)
        new=base.trace(E,x,R)
        target=base.oracle(a)
        if target!=new[-1]: return None
        harmless={}
        for r in range(1,R):
            for i in range(n):
                if old[r][i]==new[r][i]:continue
                xx=new[r].copy()
                xx[i]=old[r][i]
                if base.trace(E,xx,R-r)[-1]==target:
                    harmless.setdefault(r,[]).append((i,old[r][i]))
        fail=base.trace(E,x,R,harmless)[-1]!=target
        results.append((target!=old[-1],fail))
    return results
def study(n,R):
    count=Counter(attempts=500,excluded=0,joint_fail_increase=0,joint_fail_decrease=0)
    for j in range(500):
        outcomes=pair(n,n*100000+5000+j,R)
        if outcomes is None:
            count['excluded']+=1
            continue
        for (changed,fail),key in zip(outcomes,['decrease','increase']):
            count['answer_changes_'+key]+=int(changed)
            count['joint_fail_'+key]+=int(fail)
    return dict(count)
if __name__=='__main__':
    print(json.dumps({f'n{n}_T{R}':study(n,R) for n in [24,48] for R in [8,12,16]},indent=2))

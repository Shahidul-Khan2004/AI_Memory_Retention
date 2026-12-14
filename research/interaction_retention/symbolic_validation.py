"""Independent min-plus replay, matched-mask controls; stdlib only, no training.

Graph sampling is imported from the supplied kit to reproduce identical inputs.
Recurrence, shortest-path oracle, singleton labels and policy evaluation are new.
All policies in the small-pool diagnostic receive the SAME oracle-filtered pool.
"""
from __future__ import annotations
import argparse
from collections import defaultdict, deque
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'Findings/Reuse_Experiment_Kit'))
import trace_audit as supplied
INF = math.inf


def incoming(adj):
    inc = [[] for _ in adj]
    for u, row in enumerate(adj):
        for v, w in row.items():
            inc[v].append((u, w))
    return inc


def replay(inc, rounds, old=None, mask=(), start=None):
    """Destination-wise synchronous recurrence; retained rows skip their update."""
    x = list(start) if start is not None else [0] + [INF] * (len(inc)-1)
    states = [x]
    masks = defaultdict(set)
    for r, v in mask:
        masks[r].add(v)
    for r in range(1, rounds+1):
        y = []
        for v, parents in enumerate(inc):
            if v in masks[r]:
                y.append(old[r][v])
            else:
                y.append(min([x[v]] + [x[u]+w for u, w in parents]))
        states.append(y)
        x = y
    return states


def oracle(adj):
    """O(n^2) settled-set Dijkstra, independent of supplied heap implementation."""
    n = len(adj)
    d, pending = [0] + [INF]*(n-1), set(range(n))
    while pending:
        u = min(pending, key=lambda v: (d[v], v))
        pending.remove(u)
        for v, w in adj[u].items():
            d[v] = min(d[v], d[u]+w)
    return d


def hops(adj, sources, undirected=False):
    neighbors = [set(row) for row in adj]
    if undirected:
        for u, row in enumerate(adj):
            for v in row:
                neighbors[v].add(u)
    d = [INF]*len(adj)
    q = deque(sources)
    for u in sources:
        d[u] = 0
    while q:
        u = q.popleft()
        for v in sorted(neighbors[u]):
            if d[v] == INF:
                d[v] = d[u]+1
                q.append(v)
    return d


def clean_json(x):
    if isinstance(x, float) and not math.isfinite(x): return 'inf'
    if isinstance(x, dict): return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [clean_json(v) for v in x]
    return x


def analytic():
    adj = [{1:1}, {2:1}, {3:1}, {}]
    inc = incoming(adj)
    old = replay(incoming([{1:5}, {2:1}, {3:1}, {}]), 5)
    masks = [(), ((1,1),), ((2,1),), ((1,1),(2,1))]
    traces = [replay(inc, 4, old, m) for m in masks]
    assert [t[-1] for t in traces] == [[0,1,2,3]]*3 + [[0,1,2,7]]
    assert replay(inc,5,old,masks[-1])[-1] == [0,1,2,3]
    safe = [s for s in [(r,v) for r in range(1,4) for v in range(4)]
            if old[s[0]][s[1]] != traces[0][s[0]][s[1]]
            and replay(inc,4,old,[s])[-1] == [0,1,2,3]]
    pairs = [{'mask':m, 'wrong':replay(inc,4,old,m)[-1] != [0,1,2,3]}
             for m in combinations(safe,2)]
    return {'masks':masks, 'traces':traces, 'extra_round_repairs':True,
            'safe_changed_slots':safe, 'all_safe_slot_pairs':pairs}


def instance(n, j, T, cap):
    seed = n*100000+5000+j
    a = supplied.make_graph(n,seed)
    edge = random.Random(seed+1).choice([(u,v,w) for u,row in enumerate(a)
                                      for v,w in row.items() if w>1])
    old = replay(incoming(a),T)
    assert old == supplied.trace(supplied.edges(a),old[0],T)
    old_truth = oracle(a)
    assert old_truth == supplied.oracle(a)
    if old[-1] != old_truth: return None
    u,v,w = edge
    cases = []
    for sign in [-1,1]:
        b = [dict(row) for row in a]; b[u][v] = w+sign
        inc = incoming(b)
        fresh, truth = replay(inc,T), oracle(b)
        assert fresh == supplied.trace(supplied.edges(b),old[0],T)
        assert truth == supplied.oracle(b)
        if fresh[-1] != truth: return None
        changed = [(r,i) for r in range(1,T) for i in range(n) if old[r][i]!=fresh[r][i]]
        safe = []
        for s in changed:
            if replay(inc,T,old,[s])[-1] == truth: safe.append(s)
        def wrong(mask): return replay(inc,T,old,mask)[-1] != truth
        maximal = wrong(safe)
        # Cap the pool WITHOUT seeing any joint outcomes. Stable per-instance shuffle.
        order = safe.copy(); random.Random(seed+761).shuffle(order)
        pool = order[:cap]
        local = hops(b,[u,v],True)
        dh = [hops(b,[i]) for i in range(n)]
        def related(s,t):
            (r,i),(q,jj) = sorted((s,t))
            return r<q and dh[i][jj] <= q-r
        # Deterministic spread in the time-unrolled dependency graph; no replay labels.
        spread=[]
        for _ in pool:
            nxt=min((s for s in pool if s not in spread),
                    key=lambda s:(sum(related(s,t) for t in spread),s))
            spread.append(nxt)
        rows=[]
        for k in [1,2,4]:
            if len(pool)<k: continue
            evaluated=[(m,wrong(m)) for m in combinations(pool,k)]
            lookup={frozenset(m):bad for m,bad in evaluated}
            # Independent exact singleton risk is identically zero; shuffled tie order.
            masks={'independent':pool[:k],
                   'locality':sorted(pool,key=lambda s:(-local[s[1]],s))[:k],
                   'dependency_spread':spread[:k]}
            best=min(evaluated,key=lambda x:x[1])
            masks['joint_oracle']=list(best[0])
            outcomes={name:int(lookup[frozenset(mask)]) for name,mask in masks.items()}
            outcomes['random_expected']=sum(bad for _,bad in evaluated)/len(evaluated)
            rows.append({'k':k,'masks':masks,'failures':outcomes,
                         'any_bad_mask':any(bad for _,bad in evaluated),
                         'all_bad_masks':all(bad for _,bad in evaluated),
                         'masks_enumerated':len(evaluated),
                         'skipped_incoming_edges':{name:sum(len(inc[i]) for r,i in m)
                                                   for name,m in masks.items()}})
        # Deployable structural cone: edited edge enters v every round, then descendants.
        from_v=hops(b,[v])
        structurally_safe=[(r,i) for r in range(1,T) for i in range(n) if r < 1+from_v[i]]
        assert not wrong(structurally_safe)
        # All-slot panel avoids oracle candidate filtering; exactly matched k for every policy.
        full=[(r,i) for r in range(1,T) for i in range(n)]
        random_order=full.copy(); random.Random(seed+991).shuffle(random_order)
        unsafe=set(changed)-set(safe)
        independent_order=sorted(random_order,key=lambda s:s in unsafe)
        locality_order=sorted(full,key=lambda s:(-local[s[1]],s))
        cone_order=sorted(full,key=lambda s:(s not in set(structurally_safe),s[0]-from_v[s[1]],s))
        full_rows=[]
        for fraction in [0.1,0.3,0.5,0.8]:
            k=int(len(full)*fraction)
            masks={'random':random_order[:k],'independent':independent_order[:k],
                   'locality':locality_order[:k],'dependency_cone':cone_order[:k]}
            full_rows.append({'fraction':fraction,'k':k,
                'failures':{name:int(wrong(m)) for name,m in masks.items()},
                'cone_guarantee_applies':k<=len(structurally_safe),
                'skipped_incoming_edges':{name:sum(len(inc[i]) for r,i in m) for name,m in masks.items()}})
        cases.append({'n':n,'seed':seed,'sign':sign,'edge':edge,'T':T,
                      'answer_changed':truth!=old_truth,'changed_slots':len(changed),
                      'safe_changed_slots':len(safe),'maximal_fail':maximal,
                      'pool':pool,'small_pool':rows,'all_slots':full_rows,
                      'structural_safe_count':len(structurally_safe)})
    return cases


def summarize(cases):
    sums={}
    for n in [24,48]:
        for sign in [-1,1]:
            c=[x for x in cases if x['n']==n and x['sign']==sign]
            rows=[]
            for k in [1,2,4]:
                r=[r for x in c for r in x['small_pool'] if r['k']==k]
                if not r: continue
                rows.append({'k':k,'eligible':len(r),
                    'failures':{p:sum(x['failures'][p] for x in r) for p in r[0]['failures']},
                    'any_bad':sum(x['any_bad_mask'] for x in r),'all_bad':sum(x['all_bad_masks'] for x in r),
                    'masks_enumerated':sum(x['masks_enumerated'] for x in r)})
            full=[]
            for f in [0.1,0.3,0.5,0.8]:
                r=[r for x in c for r in x['all_slots'] if r['fraction']==f]
                full.append({'fraction':f,'eligible':len(r),'k':r[0]['k'] if r else None,
                    'failures':{p:sum(x['failures'][p] for x in r) for p in r[0]['failures']} if r else {},
                    'cone_guaranteed':sum(x['cone_guarantee_applies'] for x in r)})
            sums[f'n{n}_sign{sign}']={'included':len(c),'answer_changes':sum(x['answer_changed'] for x in c),
                'maximal_failures':sum(x['maximal_fail'] for x in c),'small_pool':rows,'all_slots':full}
    return sums


def main():
    p=argparse.ArgumentParser(); p.add_argument('--graphs',type=int,default=500)
    p.add_argument('--rounds',type=int,default=12); p.add_argument('--cap',type=int,default=12)
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'results/symbolic_extension.json')
    args=p.parse_args(); start=time.perf_counter(); cases=[]; excluded={}
    for n in [24,48]:
        excluded[n]=0
        for j in range(args.graphs):
            result=instance(n,j,args.rounds,args.cap)
            if result is None: excluded[n]+=1
            else: cases.extend(result)
    out={'config':{'graphs_per_size':args.graphs,'rounds':args.rounds,'pool_cap':args.cap},
         'python':sys.version,'seconds':time.perf_counter()-start,'excluded':excluded,
         'analytic':analytic(),'summary':summarize(cases),'cases':cases}
    args.out.write_text(json.dumps(clean_json(out),indent=2,allow_nan=False)+'\n')
    print(json.dumps(out['summary'],indent=2)); print('seconds',out['seconds'])


if __name__=='__main__': main()

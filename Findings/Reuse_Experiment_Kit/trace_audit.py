"""Small symbolic control for the edit-reuse study. CPython 3, standard library only.
Run python trace_audit.py > audit.json. No neural network or timing measurement.
A state is one synchronous Bellman-Ford distance at a specific node and round.
"""
import random, heapq, json, collections, math
INF = math.inf
R = 12
N_GRAPHS = 500
def oracle(adj):
    d = [0]+[INF]*(len(adj)-1)
    q = [(0,0)]
    while q:
        x,u = heapq.heappop(q)
        if x != d[u]: continue
        for v,w in adj[u].items():
            if x+w < d[v]:
                d[v] = x+w
                heapq.heappush(q,(x+w,v))
    return d
def make_graph(n, seed):
    g = random.Random(seed)
    # A directed ring guarantees reachability. Each node gets three extra edges.
    a = []
    for i in range(n):
        v = (i+1)%n
        targets = [v]+g.sample([j for j in range(n) if j not in (i,v)],3)
        a.append({j:g.randint(1,12) for j in targets})
    return a
def edges(a):
    return [(u,v,w) for u,adj in enumerate(a) for v,w in adj.items()]
def trace(E, x, steps, stale=None):
    out = [x]
    for r in range(1,steps+1):
        y = x.copy()
        for u,v,w in E:
            if x[u]+w < y[v]: y[v] = x[u]+w
        if stale:
            for i,value in stale.get(r,[]): y[i] = value
        x = y
        out.append(x)
    return out
def example(n,j,mode,c):
    seed=100000*n+j
    a=make_graph(n,seed)
    d=oracle(a)
    prev=trace(edges(a),[0]+[INF]*(n-1),R)
    rng=random.Random(seed+987654)
    eligible=edges(a)
    if mode=='tight_increase':
        eligible=[(u,v,w) for u,v,w in eligible if d[u]+w==d[v]]
    u,v,w=rng.choice(eligible)
    if mode=='uniform' and w>1 and rng.random()<.5:
        a[u][v]=rng.randrange(1,w)
    else:
        a[u][v]+=rng.randint(1,10)
    E=edges(a)
    sign='increases' if a[u][v]>w else 'decreases'
    target=oracle(a)
    new=trace(E,prev[0],R)
    if prev[-1]!=d or new[-1]!=target:
        c['excluded_unconverged']+=1
        return
    c['edits']+=1
    c[sign]+=1
    c['changed_answers']+=int(target!=d)
    c['changed_final_nodes']+=sum(x!=y for x,y in zip(target,d))
    # Deliberately omit the final readout round. Patch one old entry into a fresh
    # trajectory, then recompute all downstream rounds with the new input.
    harmless=collections.defaultdict(list)
    changed=0
    for r in range(1,R):
        for i in range(n):
            if prev[r][i]==new[r][i]: continue
            changed+=1
            x=new[r].copy()
            x[i]=prev[r][i]
            if trace(E,x,R-r)[-1]!=target:
                c['individually_harmful']+=1
            else:
                harmless[r].append((i,prev[r][i]))
    c['changed_intermediates']+=changed
    c['same_answer_changed_trace']+=int(target==d and changed>0)
    joint_failure=trace(E,prev[0],R,harmless)[-1]!=target
    c['joint_failures']+=int(joint_failure)
    c['joint_fail_'+sign]+=int(joint_failure)
    c['any_single_round_joint_failure']+=int(any(trace(E,prev[0],R,{r:slots})[-1]!=target for r,slots in harmless.items()))
    c['has_individually_harmless_change']+=int(bool(harmless))
def run(n,mode):
    c=collections.Counter({'attempted':N_GRAPHS,'excluded_unconverged':0,'joint_failures':0,'same_answer_changed_trace':0})
    for j in range(N_GRAPHS):example(n,j,mode,c)
    c['intermediate_slots']=c['edits']*(R-1)*n
    return dict(c)
def sanity_check():
    # Four-node chain with first weight 5 -> 1. Individually safe overrides
    # at rounds 1 and 2 are unsafe when combined. Only 4 rounds are allowed.
    E=[(0,1,1),(1,2,1),(2,3,1)]
    x=[0,INF,INF,INF]
    for rounds in [(),(1,),(2,),(1,2)]:
        end=trace(E,x,4,{r:[(1,5)] for r in rounds})[-1]
        assert end==([0,1,2,7] if len(rounds)==2 else [0,1,2,3])
if __name__=='__main__':
    sanity_check()
    print(json.dumps({f'{n}_{mode}':run(n,mode) for n in (24,48) for mode in ('uniform','tight_increase')},indent=2))

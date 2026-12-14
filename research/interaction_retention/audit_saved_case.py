"""Independently verify the repository's saved dependency counterexample.
No checkpoint loading, model inference or training; exact graph/path checks only.
"""
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
path=ROOT/'upstream/Delta-NAR/reuse-study/dependencies/case_data.json'
d=json.loads(path.read_text()); n=d['n']; source=d['source']
edges={(e['u'],e['v']):e['w'] for e in d['edges']}
# Independent widest-path fixed-point oracle.
best=[0.0]*n; best[source]=math.inf
for _ in range(n-1):
    new=best.copy()
    for (u,v),w in edges.items(): new[v]=max(new[v],min(best[u],w))
    if new==best: break
    best=new
expected=[math.inf if v=='+inf' else v for v in d['oracle_for_offline_audit']['values']]
assert best==expected
states={}
for name,s in d['states'].items():
    wrong=[]; wrong_copied=[]
    for v in range(n):
        u=v; seen=set(); capacity=math.inf
        while u!=source:
            if u in seen or u<0 or (s['pred'][u],u) not in edges:
                capacity=-math.inf; break
            seen.add(u); parent=s['pred'][u]
            capacity=min(capacity,edges[parent,u]); u=parent
        value=math.inf if s['values'][v]=='+inf' else s['values'][v]
        valid=capacity==best[v] and value==best[v]
        assert valid==s['full_valid'][v]
        if not valid:
            wrong.append(v)
            if s['copied'][v]: wrong_copied.append(v)
    states[name]={'wrong_nodes':wrong,'wrong_copied_nodes':wrong_copied,
                  'parent_33':s['pred'][33]}
assert states['old']['wrong_nodes']==[11,16,33]
assert states['actual']['wrong_nodes']==[]
out={'source':str(path.relative_to(ROOT)),'n':n,'neural_inferences':0,'states':states,
     'oracle_matches':True,'all_saved_path_validity_labels_match':True}
dest=Path(__file__).parent/'results/saved_dependency_case_audit.json'
dest.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

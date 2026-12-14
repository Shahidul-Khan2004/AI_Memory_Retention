"""Untrained CPU engineering checks. Does NOT establish neural task correctness.

Instruments a private, in-memory copy of pinned DeltaNAR.forward via AST. The
upstream checkout and model parameters are unchanged. Captures POST-GATE states.
Sparse mode is batch-one min/max only; encoder and decoder remain dense.
"""
from __future__ import annotations
import ast
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import torch

ROOT=Path(__file__).resolve().parents[2]
UPSTREAM=ROOT/'upstream/Delta-NAR'
sys.path.insert(0,str(UPSTREAM))
from src.model import DeltaNAR, collate
from src.dataset import make_episode
COMMIT='20a99bb721fcbf668783dc3326ce397b6e83aef1'


def sparse_step(model,h,he,A,retained,cache,r):
    assert h.shape[0]==1 and not model.use_attn and not model.use_triplet
    active=(~retained[0]).nonzero().flatten()
    out=h.clone()
    out[retained]=cache[r][retained]
    if not len(active): return out
    # Only real edges entering active destinations reach the message MLP.
    src,dst=(A[0,:,active]>0).nonzero(as_tuple=True)
    n,k,H=h.shape[1],len(active),h.shape[2]
    low=h.new_full((n,k,H),1e9)
    high=h.new_full((n,k,H),-1e9)
    if len(src):
        messages=model.msg(torch.cat([h[0,src],he[0,src,active[dst]]],dim=-1))
        low[src,dst]=messages; high[src,dst]=messages
    no_in=(A[0,:,active]>0).sum(dim=0)==0
    a1=low.min(dim=0).values.masked_fill(no_in[:,None],0)
    a2=high.max(dim=0).values.masked_fill(no_in[:,None],0) if model.use_minmax else a1
    new=model.upd(torch.cat([h[0,active],a1,a2],dim=-1))
    if model.use_gate:
        gate=torch.sigmoid(model.gate(new)); new=gate*new+(1-gate)*h[0,active]
    out[0,active]=new
    return out


@torch.no_grad()
def run(model,batch,cache=None,mask=None,sparse=False):
    T=model.steps or batch['n']
    if mask is None:
        mask=torch.zeros((T+1,batch['W'].shape[0],batch['n']),dtype=torch.bool)
    assert not mask[0].any() and not mask[-1].any()
    assert not mask.any() or cache is not None
    traces=[]
    def initial(h):
        traces.append(h.detach().clone()); return h
    def tap(r,h):
        if mask[r].any(): h=torch.where(mask[r].unsqueeze(-1),cache[r],h)
        traces.append(h.detach().clone()); return h
    def step(self,h,he,A,r):
        # Empty masks need a shape-compatible dummy cache, never read.
        old=cache if cache is not None else [h]*(T+1)
        return sparse_step(self,h,he,A,mask[r],old,r)
    tree=ast.parse(textwrap.dedent(inspect.getsource(DeltaNAR.forward)))
    fn=tree.body[0]
    loops=[(i,x) for i,x in enumerate(fn.body) if isinstance(x,ast.For)]
    assert len(loops)==1
    i,loop=loops[0]
    if sparse: loop.body=ast.parse('h = _step(self, h, he, A, _ + 1)').body
    loop.body+=ast.parse('h = _tap(_ + 1, h)').body
    fn.body.insert(i,ast.parse('h = _initial(h)').body[0])
    ns=dict(DeltaNAR.forward.__globals__,_initial=initial,_tap=tap,_step=step)
    exec(compile(ast.fix_missing_locations(tree),'<instrumented-forward>','exec'),ns)
    output=ns['forward'](model,batch)
    return output,traces


def max_error(a,b): return max((x-y).abs().max().item() for x,y in zip(a,b))


def count_rows(model,fn):
    counts={'message_rows':0,'update_rows':0}
    handles=[]
    for name,module in [('message_rows',model.msg[0]),('update_rows',model.upd[0])]:
        def hook(module,inputs,output,name=name):
            counts[name]+=inputs[0].numel()//inputs[0].shape[-1]
        handles.append(module.register_forward_hook(hook))
    try: out=fn()
    finally:
        for handle in handles: handle.remove()
    return out,counts


def main():
    assert subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()==COMMIT
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    results=[]
    for seed in [0,1,2]:
        torch.manual_seed(seed)
        model=DeltaNAR(hidden=16,steps=4,use_copy_safe_gate=True).eval()
        sample=make_episode(8,n_steps=1,seed=400+seed)[0]
        old_batch=collate([sample])
        # Same previous-solution features, one new weight edit. This isolates input
        # encoding while retaining an ACTUAL old neural trace. No labels used.
        new_batch={k:v.clone() if torch.is_tensor(v) else v for k,v in old_batch.items()}
        edges=(new_batch['A'][0]>0).nonzero()
        u,v=edges[0].tolist(); new_batch['W'][0,u,v]+=1
        state_hash=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
        expected=model(new_batch)
        old_out,cache=run(model,old_batch)
        fresh,trace=run(model,new_batch)
        assert max_error(expected,fresh)==0
        sparse_fresh_result,sparse_fresh_counts=count_rows(model,lambda:run(model,new_batch,sparse=True))
        assert max_error(sparse_fresh_result[0],fresh)<2e-6
        mask=torch.zeros((5,1,8),dtype=torch.bool)
        mask[1:4,0,::2]=True
        dense_result,dense_counts=count_rows(model,lambda:run(model,new_batch,cache,mask))
        sparse_result,sparse_counts=count_rows(model,lambda:run(model,new_batch,cache,mask,True))
        dense,dt=dense_result; sparse,st=sparse_result
        assert max_error(dense,sparse)<2e-6 and max_error(dt,st)<2e-6
        assert all(torch.equal(dt[r][mask[r]],cache[r][mask[r]]) for r in range(5))
        noop,_=run(model,new_batch,trace,mask)
        assert max_error(noop,fresh)==0
        reversed_calls=model(new_batch)
        assert max_error(reversed_calls,expected)==0
        assert state_hash==hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
        poisoned={k:v.clone() if torch.is_tensor(v) else v for k,v in new_batch.items()}
        for k in ['g_next','reach_next','pred_next','affected']:
            poisoned[k]=torch.zeros_like(poisoned[k])
        assert max_error(model(poisoned),expected)==0
        results.append({'seed':seed,'trace_shape':[len(cache),*cache[0].shape],
            'trace_bytes':sum(h.numel()*h.element_size() for h in cache),
            'retained_slots':int(mask.sum()),'original_forward_max_error':max_error(expected,fresh),
            'dense_sparse_output_max_error':max_error(dense,sparse),
            'dense_sparse_trace_max_error':max_error(dt,st),'dense_counts':dense_counts,
            'sparse_fresh_counts':sparse_fresh_counts,'sparse_counts':sparse_counts,
            'intervention_output_delta':max_error(fresh,dense),
            'noop_equal':True,'cached_values_exact':True,'parameters_unchanged':True,
            'labels_do_not_affect_forward':True,'calls_do_not_retain_old_hidden':True})
    out={'status':'engineering_checks_only_untrained','commit':COMMIT,'torch':torch.__version__,
         'python':sys.version,'training_steps':0,'device':'cpu','results':results,
         'limitations':['No learned-task correctness claim','No latency benchmark',
                        'Dense encoder/decoder retained','Sparse path only batch-one min/max']}
    path=Path(__file__).parent/'results/hidden_state_probe.json'
    path.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))


if __name__=='__main__': main()

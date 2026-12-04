"""Experimental block-centroid attention probe; does not change inference defaults.

Use real first-step, first-joint-block Q/K/V from a completed Ming run.
Sample exact attention mass and output error across all heads and image blocks.
The gathered SDPA path truly omits keys, but is not a fused sparse Metal kernel.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import mlx.core as mx


def block_means(x, block):
    return np.stack([x[i:i+block].astype(np.float32).mean(axis=0)
                     for i in range(0, len(x), block)])


def select_blocks(q, k, block, fraction, mandatory_start):
    """Keep own block and any block intersecting reference/text; rank the rest."""
    nq, nk = math.ceil(len(q)/block), math.ceil(len(k)/block)
    if len(q)!=len(k) or not 0 < fraction <= 1 or not 0 <= mandatory_start <= len(k):
        raise ValueError("expected aligned full attention and a valid key budget")
    scores = block_means(q, block) @ block_means(k, block).T
    mandatory = np.arange(mandatory_start//block, nk)
    count = min(nk, max(math.ceil(nk*fraction), len(mandatory)+1))
    selections = []
    for i in range(nq):
        fixed = np.unique(np.r_[mandatory, i])
        rank = np.argsort(-scores[i], kind="stable")
        extra = rank[~np.isin(rank, fixed)][:count-len(fixed)]
        selections.append(np.sort(np.r_[fixed, extra]))
    return np.stack(selections).astype(np.int32)


def token_indices(selection, block, length):
    idx = selection[...,None]*block + np.arange(block)
    idx = idx.reshape(len(selection),-1)
    return np.minimum(idx,length-1).astype(np.int32), idx<length


def gathered_sdpa(q,k,v,selection,block,group=4):
    """Single head [L,D]; batch query blocks with their actually gathered keys."""
    length,dim=q.shape
    if selection.shape[1]==math.ceil(length/block):
        return mx.fast.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],
                                                    scale=dim**-.5)[0,0]
    pad=(-length)%block
    qp=mx.pad(q,[(0,pad),(0,0)]).reshape(-1,block,dim)
    idx,valid=token_indices(selection,block,length)
    out=[]
    for i in range(0,len(selection),group):
        ids=mx.array(idx[i:i+group]); mask=mx.array(valid[i:i+group])[:,None,None,:]
        y=mx.fast.scaled_dot_product_attention(qp[i:i+group,None],k[ids][:,None],
                                               v[ids][:,None],scale=dim**-.5,mask=mask)
        mx.eval(y);out.append(y[:,0])
    return mx.concatenate(out,axis=0).reshape(-1,dim)[:length]


def sampled_errors(q,k,v,selection,block,prepared=None):
    length,dim=q.shape
    # Three deterministic positions per query block, including partial blocks.
    rows=np.unique(np.minimum(np.arange(0,length,block)[:,None]+np.array([0,block//2,block-1]),length-1))
    ids,valid=token_indices(selection,block,length)
    allowed=np.zeros((len(rows),length),dtype=bool)
    for i,row in enumerate(rows):
        b=row//block; allowed[i,ids[b,valid[b]]]=True
    if prepared is None:
        qi=q[mx.array(rows.astype(np.int32))].astype(mx.float32)
        probs=mx.softmax((qi @ k.astype(mx.float32).T)*dim**-.5,axis=-1)
        dense=probs @ v.astype(mx.float32)
        mx.eval(probs,dense)
    else:
        probs,dense=prepared
    mask=mx.array(allowed)
    mass=mx.sum(mx.where(mask,probs,0),axis=-1)
    sparse=(mx.where(mask,probs,0)/mx.maximum(mass[:,None],1e-30)) @ v.astype(mx.float32)
    mx.eval(mass,dense,sparse)
    m=np.asarray(mass)
    rel=float((mx.sqrt(mx.mean((dense-sparse)**2))/mx.maximum(mx.sqrt(mx.mean(dense**2)),1e-12)).item())
    return dict(sampled_queries=len(rows),mass_mean=float(m.mean()),mass_p05=float(np.quantile(m,.05)),
                mass_min=float(m.min()),relative_rmse=rel,density=float(allowed.mean()))


def probe(q,k,v,block,mandatory_start,fractions):
    qn,kn=np.asarray(q.astype(mx.float32)),np.asarray(k.astype(mx.float32))
    length,dim=q.shape
    rows=np.unique(np.minimum(np.arange(0,length,block)[:,None]+np.array([0,block//2,block-1]),length-1))
    qi=q[mx.array(rows.astype(np.int32))].astype(mx.float32)
    probs=mx.softmax((qi @ k.astype(mx.float32).T)*dim**-.5,axis=-1)
    dense=probs @ v.astype(mx.float32)
    mx.eval(probs,dense)
    return {str(f):sampled_errors(q,k,v,select_blocks(qn,kn,block,f,mandatory_start),block,(probs,dense)) for f in fractions}


def capture(source,run):
    from PIL import Image
    from ming_layer.pipeline import load_dit,reference_latent,config
    from ming_layer.scheduler import FlowMatchEuler
    from ming_layer.torch_rng import randn
    from ming_layer import kernels
    import hashlib
    r=json.loads((run/'result.json').read_text())
    assert r['stage']=='generated_pending_visual_qa'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==r['input_sha256']
    ref=reference_latent(Image.open(source),tuple(r['bucket']))
    _,c,h,w=ref.shape
    n=r['num_layers']+1
    latents=mx.array(randn((n,c,h,w),r['seed']).transpose(1,0,2,3)[None]).astype(mx.bfloat16)
    ts,_=FlowMatchEuler(config('scheduler/scheduler_config.json')).schedule(r['steps'],(h//2)*(w//2))
    t=mx.array([(1000-float(ts[0]))/1000],dtype=mx.float32)
    d=load_dit(stream_dit=True,stream_refiners=True,ffn_chunk=2048,head_chunk=10)
    data=mx.load(str(run/'conditions.safetensors'))
    pos=d.encode_condition(data['cond']);pos2=data['cond2']
    cap_len=pos.shape[1]+pos2.shape[1]
    image,adaln,lay,_=d.prepare_image(latents,t,cap_len,ref)
    caption=d.prepare_context(pos,pos2,h,w,n+1)
    x=mx.concatenate([image,caption],axis=1);mx.eval(x)
    assert lay.get('mask_uni') is None
    joint=d._stream_joint()
    try:
        b=next(joint)
        mod=b.adaLN_modulation[0](adaln)[:,None,:]
        sm,_,_,_=mx.split(mod,4,-1)
        inp=b.attention_norm1(x)*(1+sm)
        mx.eval(inp)
        a=b.attention;cos,sin=lay['uni'];L=inp.shape[1]
        for start in range(0,a.n_heads,10):
            end=min(start+10,a.n_heads);D=a.head_dim
            sl=slice(start*D,end*D)
            q,k,v=[(inp@fn.weight[sl].T).reshape(1,L,end-start,D) for fn in (a.to_q,a.to_k,a.to_v)]
            q=kernels.qk_norm_rope(q,a.norm_q.weight,cos,sin,a.norm_q.eps)
            k=kernels.qk_norm_rope(k,a.norm_k.weight,cos,sin,a.norm_k.eps)
            v=v.transpose(0,2,1,3);mx.eval(q,k,v)
            for j in range(end-start):
                yield start+j,q[0,j],k[0,j],v[0,j],n*(h//2)*(w//2)
    finally:
        joint.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--block',type=int,default=256)
    args=p.parse_args();mx.set_cache_limit(256<<20)
    fractions=[.25,.5,.75,1.]
    report=dict(scope='Actual initial positive CFG first joint block only; sampled dense attention, no image-quality or full-model speed claim',block=args.block,heads=[],timings=[])
    for i,q,k,v,mandatory in capture(args.source,args.run):
        report['tokens']=q.shape[0];report['mandatory_start']=mandatory
        row=dict(head=i,metrics=probe(q,k,v,args.block,mandatory,fractions))
        report['heads'].append(row)
        print('head',i,row['metrics'],flush=True)
        # Actual native SDPA timing for representative head 0. Selection overhead included.
        if i==0:
            for fraction in [1.,.75,.5,.25]:
                def run():
                    if fraction==1.:
                        return mx.fast.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],scale=q.shape[-1]**-.5)[0,0]
                    sel=select_blocks(np.asarray(q.astype(mx.float32)),np.asarray(k.astype(mx.float32)),args.block,fraction,mandatory)
                    return gathered_sdpa(q,k,v,sel,args.block)
                y=run();mx.eval(y);times=[]
                for _ in range(3):
                    t=time.perf_counter();y=run();mx.eval(y);times.append(time.perf_counter()-t)
                report['timings'].append(dict(head=i,fraction=fraction,seconds=times,median_s=statistics.median(times)))
                print('timing',report['timings'][-1],flush=True)
        args.out.write_text(json.dumps(report,indent=2)+'\n')
    assert len(report['heads'])==30
    report['complete']=True
    args.out.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()

"""Spatial KV compression feasibility on real Ming activations; no runtime defaults changed."""
import argparse,json,math,statistics,time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx
from tools.probe_attention_sparsity import capture


def pool(x,frames,h,w,ph,pw):
    if h%ph or w%pw or not 0<frames*h*w<=x.shape[-2]:
        raise ValueError("invalid grid")
    n=frames*h*w
    d=x.shape[-1]
    body=x[...,:n,:].reshape(*x.shape[:-2],frames,h//ph,ph,w//pw,pw,d)
    body=mx.mean(body.astype(mx.float32),axis=(-4,-2)).astype(x.dtype)
    body=body.reshape(*x.shape[:-2],n//(ph*pw),d)
    return mx.concatenate([body,x[...,n:,:]],axis=-2)


def compressed(q,k,v,frames,h,w,ph,pw):
    # Every original query is retained. Do not pool reference or caption.
    # log(group size) preserves softmax multiplicity for identical keys.
    pk,pv=pool(k,frames,h,w,ph,pw),pool(v,frames,h,w,ph,pw)
    n=frames*h*w//(ph*pw)
    mask=mx.concatenate([mx.full((n,),math.log(ph*pw),dtype=q.dtype),
                         mx.zeros((k.shape[-2]-frames*h*w,),dtype=q.dtype)])
    return mx.fast.scaled_dot_product_attention(q[None,None],pk[None,None],pv[None,None],
                        scale=q.shape[-1]**-.5,mask=mask[None,None,None,:])[0,0]


def error(ref,y):
    a,b=ref.astype(mx.float32),y.astype(mx.float32)
    return float((mx.sqrt(mx.mean((a-b)**2))/mx.maximum(mx.sqrt(mx.mean(a*a)),1e-12)).item())


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=json.loads((a.run/'result.json').read_text())
    h,w=(v//16 for v in r['bucket']);frames=r['num_layers']+1
    modes=[(1,2),(2,1),(2,2),(2,4)]
    report=dict(scope='First positive joint block of completed native run; one head at a time, full query outputs, includes KV pooling, no image quality claim',grid=[h,w],frames=frames,heads=[])
    mx.set_cache_limit(256<<20)
    for i,q,k,v,mandatory in capture(a.source,a.run):
        assert mandatory==frames*h*w
        dense=lambda:mx.fast.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],scale=q.shape[-1]**-.5)[0,0]
        ref=dense();mx.eval(ref)
        fs={'dense':dense}
        for ph,pw in modes:
            if h%ph==0 and w%pw==0:fs[f'{ph}x{pw}']=lambda ph=ph,pw=pw:compressed(q,k,v,frames,h,w,ph,pw)
        row=dict(head=i,modes={})
        for name,fn in fs.items():
            y=fn();mx.eval(y)
            row['modes'][name]=dict(relative_rmse=error(ref,y),seconds=[])
        for rep in range(3):
            for name in (list(fs) if rep%2==0 else list(reversed(fs))):
                t=time.perf_counter();y=fs[name]();mx.eval(y)
                row['modes'][name]['seconds'].append(time.perf_counter()-t)
        for name,m in row['modes'].items():
            m['median_s']=statistics.median(m['seconds'])
            m['key_fraction']=1. if name=='dense' else (mandatory/int(name[0])/int(name[-1])+k.shape[0]-mandatory)/k.shape[0]
        report['heads'].append(row);a.out.write_text(json.dumps(report,indent=2)+'\n')
        print(i,{name:(round(m['relative_rmse'],4),round(m['median_s'],4)) for name,m in row['modes'].items()},flush=True)
    report['complete']=True;a.out.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

"""Actual Ming block timing for arbitrary query rows; not full-generation quality."""
import argparse,json,statistics,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from ming_layer.dit import TransformerBlock
from ming_layer.pipeline import config
from ming_layer.token_cache import TokenResidualCache,TokenState,signature
from ming_layer.optimization import fuse_block
from tools.bench_interactive_budget import capture

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--fractions',type=float,nargs='+',default=[0.,.25,.5,.75,.9]);p.add_argument('--with-cache',action='store_true');p.add_argument('--fused',action='store_true');a=p.parse_args()
    if not all(0<=f<1 for f in a.fractions):raise ValueError('invalid fractions')
    mx.set_cache_limit(512<<20)
    x,ad,cos,sin,mask,weights=capture(a.source,a.run)
    cfg=config('transformer/config.json')
    b=TransformerBlock(cfg['dim'],cfg['n_heads'],cfg['norm_eps'],cfg['qk_norm'])
    b.load_weights(list(weights.items()),strict=True)
    if a.fused:fuse_block(b);b.attention.packed_qkv=True
    mx.eval(b.parameters())
    r=json.loads((a.run/'result.json').read_text());frame=np.prod(r['bucket'])//256
    generated=(r['num_layers']+1)*frame
    assert generated<x.shape[1]
    ref=b(x,mask,cos,sin,ad);mx.eval(ref)
    report=dict(scope='Initial positive first joint block, real BF16 weights and inputs, warm resident block; all current K/V kept. Selection uses deterministic random rows for kernel comparison, not a measured stability policy. Excludes selection and residual merge overhead.',tokens=x.shape[1],generated_tokens=int(generated),fused=a.fused,rows=[])
    rng=np.random.default_rng(42)
    for fraction in a.fractions:
        skip=np.concatenate([rng.choice(frame,int(frame*fraction),replace=False)+i*frame for i in range(r['num_layers']+1)])
        rows=np.setdiff1d(np.arange(x.shape[1],dtype=np.int32),skip).astype(np.int32)
        ix=mx.array(rows)
        fn=(lambda:b(x,mask,cos,sin,ad)) if fraction==0 else (lambda:b(x,mask,cos,sin,ad,query_rows=ix))
        y=fn();mx.eval(y)
        target=ref[:,ix].astype(mx.float32);err=y.astype(mx.float32)-target
        rmse=float((mx.sqrt(mx.mean(err*err))/mx.maximum(mx.sqrt(mx.mean(target*target)),1e-12)).item())
        exact=bool(mx.array_equal(y,ref[:,ix]).item());del y,target,err
        times=[];mx.reset_peak_memory()
        for _ in range(3):
            t=time.perf_counter();y=fn();mx.eval(y);times.append(time.perf_counter()-t);del y
        row=dict(requested_generated_reuse=fraction,active_rows=len(rows),active_fraction=len(rows)/x.shape[1],median_s=statistics.median(times),seconds=times,relative_rmse=rmse,exact=exact,peak_gib=mx.get_peak_memory()/2**30)
        if a.with_cache and fraction:
            # Same-input replay isolates real policy and merge overhead. The
            # cached residual is exact for this input, not a temporal quality test.
            cache=TokenResidualCache(fraction,.25,1<<30,1)
            cache.configure(x,int(generated))
            prior=(ref[:,:generated].astype(mx.float32)-x[:,:generated].astype(mx.float32)).astype(x.dtype)
            sig=signature(x,int(generated));mx.eval(prior,sig)
            def hit():
                cache.entries[0]=TokenState(sig,prior,np.zeros(generated,dtype=np.uint8))
                return cache.run(0,b,x,mask,cos,sin,ad,int(generated),int(frame),False,2)
            y=hit();mx.eval(y)
            rr=y.astype(mx.float32)-ref.astype(mx.float32)
            row['same_input_cache_relative_rmse']=float((mx.sqrt(mx.mean(rr*rr))/mx.maximum(mx.sqrt(mx.mean(ref.astype(mx.float32)**2)),1e-12)).item())
            del y,rr
            times=[];mx.reset_peak_memory()
            for _ in range(3):
                t=time.perf_counter();y=hit();mx.eval(y);times.append(time.perf_counter()-t);del y
            row.update(cache_hit_median_s=statistics.median(times),cache_hit_seconds=times,cache_hit_reused=cache.log[-1]['reused'],cache_hit_peak_gib=mx.get_peak_memory()/2**30)
            del cache,prior,sig
        report['rows'].append(row);print(row,flush=True)
        a.out.write_text(json.dumps(report,indent=2)+'\n')
    if a.with_cache:report['cache_scope']='Same-input exact residual replay includes signature, CPU selection, active query/FFN and residual reconstruction; not temporal reuse quality.'
    report['complete']=True;a.out.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

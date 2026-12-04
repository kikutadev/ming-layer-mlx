"""Actual Ming block timing for arbitrary query rows; not full-generation quality."""
import argparse,json,statistics,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from ming_layer.dit import TransformerBlock
from ming_layer.pipeline import config
from ming_layer.token_cache import selected_block
from tools.bench_interactive_budget import capture

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    mx.set_cache_limit(512<<20)
    x,ad,cos,sin,mask,weights=capture(a.source,a.run)
    cfg=config('transformer/config.json')
    b=TransformerBlock(cfg['dim'],cfg['n_heads'],cfg['norm_eps'],cfg['qk_norm'])
    b.load_weights(list(weights.items()),strict=True);mx.eval(b.parameters())
    r=json.loads((a.run/'result.json').read_text());frame=np.prod(r['bucket'])//256
    generated=(r['num_layers']+1)*frame
    assert generated<x.shape[1]
    ref=b(x,mask,cos,sin,ad);mx.eval(ref)
    report=dict(scope='Initial positive first joint block, real BF16 weights and inputs, warm resident block; all current K/V kept. Selection uses deterministic random rows for kernel comparison, not a measured stability policy. Excludes selection and residual merge overhead.',tokens=x.shape[1],generated_tokens=int(generated),rows=[])
    rng=np.random.default_rng(42)
    for fraction in (0.,.25,.5,.75,.9):
        skip=np.concatenate([rng.choice(frame,int(frame*fraction),replace=False)+i*frame for i in range(r['num_layers']+1)])
        rows=np.setdiff1d(np.arange(x.shape[1],dtype=np.int32),skip).astype(np.int32)
        ix=mx.array(rows)
        fn=(lambda:b(x,mask,cos,sin,ad)) if fraction==0 else (lambda:selected_block(b,x,mask,cos,sin,ad,ix))
        y=fn();mx.eval(y)
        target=ref[:,ix].astype(mx.float32);err=y.astype(mx.float32)-target
        rmse=float((mx.sqrt(mx.mean(err*err))/mx.maximum(mx.sqrt(mx.mean(target*target)),1e-12)).item())
        exact=bool(mx.array_equal(y,ref[:,ix]).item());del y,target,err
        times=[];mx.reset_peak_memory()
        for _ in range(3):
            t=time.perf_counter();y=fn();mx.eval(y);times.append(time.perf_counter()-t);del y
        row=dict(requested_generated_reuse=fraction,active_rows=len(rows),active_fraction=len(rows)/x.shape[1],median_s=statistics.median(times),seconds=times,relative_rmse=rmse,exact=exact,peak_gib=mx.get_peak_memory()/2**30)
        report['rows'].append(row);print(row,flush=True)
        a.out.write_text(json.dumps(report,indent=2)+'\n')
    report['complete']=True;a.out.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

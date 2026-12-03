"""Real attention inputs; compare native SDPA, forced fused, query tiling and FP16.
All queries attend to every key, no attention approximation in the tiled cases.
"""
import json,statistics,time,gc,sys
from pathlib import Path
from bench_common import capture_block,error
import mlx.core as mx
from ming_layer import kernels
for resolution in [512,1024]:
    captured,weights,make,prepare=capture_block(resolution)
    b=make(mx.bfloat16);x=captured['x'];ad=captured['adaln']
    mod=b.adaLN_modulation[0](ad)[:,None,:];sm,gm,sf,gf=mx.split(mod,4,-1)
    inp=b.attention_norm1(x)*(1+sm);att=b.attention
    B,L,D=inp.shape
    q,k,v=(fn(inp).reshape(B,L,att.n_heads,att.head_dim) for fn in (att.to_q,att.to_k,att.to_v))
    cos,sin=captured['cos'],captured['sin']
    q=kernels.qk_norm_rope(q,att.norm_q.weight,cos,sin,att.norm_q.eps)
    k=kernels.qk_norm_rope(k,att.norm_k.weight,cos,sin,att.norm_k.eps)
    v=v.transpose(0,2,1,3)
    mx.eval(q,k,v)
    mask=captured['mask'];scale=att.head_dim**-.5
    assert mask is None,'learned padding test'
    q16,k16,v16=[a.astype(mx.float16) for a in (q,k,v)]
    ranges=[float(mx.max(mx.abs(a)).item()) for a in (q,k,v)]
    half_finite=all(bool(mx.all(mx.isfinite(a)).item()) for a in (q16,k16,v16))
    mx.eval(q16,k16,v16)
    modes={'native':lambda:mx.fast.scaled_dot_product_attention(q,k,v,scale=scale),
           'forced_fused':lambda:mx.fast.scaled_dot_product_attention(q,k,v,scale=scale,force_fused=True)}
    def tiled(chunk):
        pieces=[]
        for j in range(0,L,chunk):
            o=mx.fast.scaled_dot_product_attention(q[:,:,j:j+chunk,:],k,v,scale=scale)
            mx.eval(o);pieces.append(o)
        return mx.concatenate(pieces,axis=2)
    modes.update({f'tiled_{n}':lambda n=n:tiled(n) for n in (512,2048,4096)})
    if half_finite:modes['fp16_attention']=lambda:mx.fast.scaled_dot_product_attention(q16,k16,v16,scale=scale).astype(mx.bfloat16)
    ref=modes['native']();mx.eval(ref)
    results={}
    for name,fn in modes.items():
        try:
            out=fn();mx.eval(out)
            results[name]=dict(error=error(ref,out),exact=bool(mx.array_equal(ref,out).item()),seconds=[],peak_gib=[])
        except Exception as e:results[name]=dict(error=str(e))
    for rep in range(3):
        for name in (list(modes) if rep%2==0 else list(reversed(modes))):
            if 'seconds' not in results[name]:continue
            mx.reset_peak_memory();start=time.perf_counter();out=modes[name]();mx.eval(out)
            results[name]['seconds'].append(time.perf_counter()-start);results[name]['peak_gib'].append(mx.get_peak_memory()/2**30)
    for name,r in results.items():
        if 'seconds' in r:r['median_s']=statistics.median(r['seconds'])
        print(resolution,name,r,flush=True)
    report=dict(resolution=resolution,shape=list(q.shape),qkv_max=ranges,fp16_finite=half_finite,modes=results)
    Path(f'research/dit-attention-{resolution}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    del b,x,ad,mod,sm,gm,sf,gf,inp,att,q,k,v,q16,k16,v16,modes,ref,out,captured,weights,make,prepare
    gc.collect();mx.clear_cache()

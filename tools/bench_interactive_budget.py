"""Matched real first-block budget at native resolution; not full-image timing."""
import argparse,json,time,statistics,gc,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from mlx.utils import tree_flatten
from PIL import Image
from ming_layer.pipeline import load_dit,reference_latent,config
from ming_layer.dit import TransformerBlock
from ming_layer.optimization import fuse_block,convert_fp16_block
from ming_layer.torch_rng import randn
from ming_layer.scheduler import FlowMatchEuler

def capture(source,run):
    import hashlib
    r=json.loads((run/'result.json').read_text())
    assert r['stage']=='generated_pending_visual_qa'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==r['input_sha256']
    ref=reference_latent(Image.open(source),tuple(r['bucket']))
    _,c,h,w=ref.shape
    frames=r['num_layers']+1
    z=mx.array(randn((frames,c,h,w),r['seed']).transpose(1,0,2,3)[None]).astype(mx.bfloat16)
    ts,_=FlowMatchEuler(config('scheduler/scheduler_config.json')).schedule(r['steps'],(h//2)*(w//2))
    t=mx.array([(1000-float(ts[0]))/1000],dtype=mx.float32)
    d=load_dit(stream_dit=True,stream_refiners=True,ffn_chunk=2048,head_chunk=10)
    cond=mx.load(str(run/'conditions.safetensors'))
    pos=d.encode_condition(cond['cond']);pos2=cond['cond2']
    image,ad,lay,_=d.prepare_image(z,t,pos.shape[1]+pos2.shape[1],ref)
    cap=d.prepare_context(pos,pos2,h,w,frames+1)
    x=mx.concatenate([image,cap],axis=1)
    cos,sin=lay['uni'];mask=lay.get('mask_uni')
    mx.eval(x,ad,cos,sin)
    gen=d._stream_joint()
    try:
        block=next(gen)
        weights=dict(tree_flatten(block.parameters()))
        mx.eval(*weights.values())
    finally:gen.close()
    return x,ad,cos,sin,mask,weights

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();mx.set_cache_limit(512<<20)
    x,ad,cos,sin,mask,weights=capture(a.source,a.run)
    cfg=config('transformer/config.json')
    modes=[('stream_style_bf16',10,2048,False,False,False),
           ('wide_bf16',0,0,False,False,False),
           ('wide_fused_bf16',0,0,True,False,False),
           ('wide_fused_fp16_attention',0,0,True,True,False),
           ('wide_fused_fp16_projections_attention',0,0,True,True,True)]
    report=dict(scope='Actual first positive joint block, same initial activation, weights and resolution. Resident single block, excludes weights load, conditioning and rest of model; not end-to-end speed.',shape=list(x.shape),modes={})
    ref=None
    for name,hc,fc,fused,halfatt,halfproj in modes:
        b=TransformerBlock(cfg['dim'],cfg['n_heads'],cfg['norm_eps'],cfg['qk_norm'])
        b.load_weights(list(weights.items()),strict=True)
        if fused:fuse_block(b)
        b.attention.packed_qkv=fused
        b.attention.head_chunk=hc;b.feed_forward.chunk_size=fc
        if halfatt:
            import math
            maxw=max(float(mx.max(mx.abs(n.weight.astype(mx.float32))).item()) for n in (b.attention.norm_q,b.attention.norm_k))
            assert maxw*math.sqrt(2*b.attention.head_dim)*2<65504
            b.attention.fp16_attention=True
        if halfproj:convert_fp16_block(b)
        mx.eval(b.parameters())
        y=b(x,mask,cos,sin,ad);mx.eval(y)
        if ref is None:ref=y
        delta=y.astype(mx.float32)-ref.astype(mx.float32)
        finite=bool(mx.all(mx.isfinite(y)).item())
        row=dict(finite=finite,exact=bool(mx.array_equal(y,ref).item()),relative_rmse=float((mx.sqrt(mx.mean(delta*delta))/mx.maximum(mx.sqrt(mx.mean(ref.astype(mx.float32)**2)),1e-12)).item()) if finite else None,seconds=[])
        del delta,y
        mx.reset_peak_memory()
        for _ in range(3):
            t=time.perf_counter();y=b(x,mask,cos,sin,ad);mx.eval(y)
            row['seconds'].append(time.perf_counter()-t)
            del y
        row['median_s']=statistics.median(row['seconds']);row['peak_gib']=mx.get_peak_memory()/2**30
        report['modes'][name]=row
        a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(name,row,flush=True)
        del b;gc.collect();mx.clear_cache()
    report['complete']=True
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()

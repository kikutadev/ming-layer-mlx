"""Actual checkpoint and captured first joint block input; warmed interleaved timings."""
import gc,json,sys,time,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import mlx.nn as nn
from PIL import Image
from ming_layer.pipeline import config,studio_to_official,reference_latent,bucket,WEIGHTS
from ming_layer.dit import DiT,TransformerBlock
from ming_layer.torch_rng import randn
from ming_layer.scheduler import FlowMatchEuler
from ming_layer.quantize import quantize_module

def capture_block(resolution=512):
    mx.set_cache_limit(256<<20)
    im=Image.open('../living-illustration/assets/original.png')
    ref=reference_latent(im,bucket(im.height,im.width,resolution))
    _,c,h,w=ref.shape
    data=mx.load('weights/cafe-conditions.safetensors')
    # The first joint input only needs the embedding and refiner stacks.
    # Load the actual first joint block, not the remaining 29 blocks.
    cfg=config('transformer/config.json')
    prefix_cfg=dict(cfg,n_layers=1)
    d=DiT(prefix_cfg,config('mlp/config.json'))
    raw=mx.load(str(WEIGHTS/'dit/ming_image_0.2_design_layer_bf16.safetensors'))
    partial={k:v for k,v in raw.items() if not k.startswith('layers.') or k.startswith('layers.0.')}
    del raw
    d.load_weights(list(studio_to_official(partial).items()),strict=True)
    del partial
    mx.eval(d.parameters())
    pos=d.encode_condition(data['cond']);pos2=data['cond2']
    x=mx.array(randn((4,c,h,w),42).transpose(1,0,2,3)[None]).astype(mx.bfloat16)
    ts,_=FlowMatchEuler(config('scheduler/scheduler_config.json')).schedule(12,(h//2)*(w//2))
    t=mx.array([(1000-float(ts[0]))/1000],dtype=mx.float32)
    cap_len=pos.shape[1]+pos2.shape[1]
    image,adaln,lay,_=d.prepare_image(x,t,cap_len,ref)
    caption=d.prepare_context(pos,pos2,h,w,5)
    u=mx.concatenate([image,caption],axis=1)
    cos,sin=lay["uni"];mx.eval(u,adaln,cos,sin)
    captured=dict(x=u,mask=lay.get("mask_uni"),cos=cos,sin=sin,adaln=adaln)
    from mlx.utils import tree_flatten
    weights=dict(tree_flatten(d.layers[0].parameters()))
    del d,ref,pos,pos2,data,x,image,caption,lay,u,adaln,cos,sin
    gc.collect();mx.clear_cache()
    cfg=config('transformer/config.json')
    def make(dtype):
        b=TransformerBlock(cfg['dim'],cfg['n_heads'],cfg['norm_eps'],cfg['qk_norm'])
        b.load_weights([(k,v.astype(dtype)) for k,v in weights.items()],strict=True)
        mx.eval(b.parameters());return b
    def prepare(b,dtype):
        x=captured['x'].astype(dtype);ad=captured['adaln'].astype(dtype)
        return lambda:b(x,captured['mask'],captured['cos'],captured['sin'],ad)
    return captured,weights,make,prepare

def error(a,b):
    a,b=a.astype(mx.float32),b.astype(mx.float32);z=a-b
    if not bool(mx.all(mx.isfinite(b)).item()):return dict(finite=False,mae=None,rmse=None,relative_rmse=None,max_abs=None)
    return dict(mae=float(mx.mean(mx.abs(z)).item()),rmse=float(mx.sqrt(mx.mean(z*z)).item()),relative_rmse=float((mx.sqrt(mx.mean(z*z))/mx.sqrt(mx.mean(a*a))).item()),max_abs=float(mx.max(mx.abs(z)).item()),finite=bool(mx.all(mx.isfinite(b)).item()))
def bench(f):
    z=f();mx.eval(z)
    times=[];mx.reset_peak_memory()
    for _ in range(3):
        start=time.perf_counter();z=f();mx.eval(z);times.append(time.perf_counter()-start)
    return z,dict(seconds=times,median_s=statistics.median(times),peak_gib=mx.get_peak_memory()/2**30)

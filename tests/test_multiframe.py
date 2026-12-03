import json
from pathlib import Path
import mlx.core as mx
import numpy as np
from ming_layer.dit import DiT, rope_cos_sin
from ming_layer.sampling import sample

def tiny():
    cfg = dict(dim=32,n_heads=2,norm_eps=1e-5,all_patch_size=[2],all_f_patch_size=[1],
               in_channels=4,axes_dims=[4,6,6],cap_feat_dim=8,n_layers=1,n_refiner_layers=1,
               alignment_padding_mode="learned",multi_frame_output=True)
    return DiT(cfg,dict(use_identity_mlp=True))

def test_multiframe_layout():
    d=tiny()
    layout=d._layout(4,6,5,3)
    assert layout["n_img"]==18 and layout["img_pad"]==14 and layout["cap_pad"]==27
    pos=np.array([[f,h,w] for f in range(33,36) for h in range(2) for w in range(3)]+[[0,0,0]]*14)
    cos,sin=rope_cos_sin(pos,d.axes_dims,d.theta)
    assert np.allclose(np.array(layout["x"][0]),np.array(cos))
    assert np.allclose(np.array(layout["x"][1]),np.array(sin))

def test_reference_and_shapes():
    mx.random.seed(1)
    d=tiny()
    x=mx.random.normal((1,4,3,4,6))
    ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8))
    t=mx.array([0.5])
    a=d(x,t,cap,reference=ref)
    b=d(x,t,cap,reference=ref*0)
    mx.eval(a,b)
    assert a.shape == (1,4,3,4,6)
    assert bool(mx.all(mx.isfinite(a)).item())
    assert float(mx.max(mx.abs(a-b)).item())>1e-6
    assert d(x[:,:,0],t,cap).shape==(1,4,4,6)

def test_sampler():
    d=tiny()
    sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8))
    result=sample(d,sc,ref,cap,None,num_layers=2,steps=2)
    assert result.shape==(1,4,2,4,6)
    assert bool(mx.all(mx.isfinite(result)).item())

def test_cached_context_exact():
    d=tiny()
    sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8))
    direct=mx.random.normal((1,3,32))
    a=sample(d,sc,ref,cap,direct,num_layers=2,steps=3,cache_context=False)
    b=sample(d,sc,ref,cap,direct,num_layers=2,steps=3,cache_context=True)
    assert bool(mx.array_equal(a,b).item())

def test_fused_and_trimmed():
    from ming_layer.optimization import optimize_dit
    d=tiny()
    x=mx.random.normal((1,4,3,4,6))
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8));t=mx.array([.5])
    a=d(x,t,cap,reference=ref);mx.eval(a)
    optimize_dit(d,fused=True)
    d.trim_output=True
    b=d(x,t,cap,reference=ref);mx.eval(b)
    assert np.allclose(np.asarray(a),np.asarray(b),atol=1e-5)

def test_batch_cfg():
    d=tiny();sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8));direct=mx.random.normal((1,3,32))
    a=sample(d,sc,ref,cap,direct,num_layers=2,steps=2,cfg_batch=False)
    b=sample(d,sc,ref,cap,direct,num_layers=2,steps=2,cfg_batch=True)
    assert np.allclose(np.asarray(a),np.asarray(b),atol=1e-4)

def test_dequant_linear():
    import mlx.nn as nn
    from ming_layer.optimization import DequantLinear
    l=nn.Linear(64,32,bias=False)
    l.set_dtype(mx.bfloat16)
    q=nn.QuantizedLinear.from_linear(l,bits=8,group_size=64)
    d=DequantLinear(q)
    x=mx.random.normal((2,4,64)).astype(mx.bfloat16)
    w=mx.dequantize(q.weight,q.scales,q.biases,bits=8,group_size=64,dtype=mx.bfloat16)
    assert bool(mx.array_equal(d(x),x@w.T).item())
    assert sum(a.nbytes for _,a in __import__('mlx.utils',fromlist=['tree_flatten']).tree_flatten(d.parameters()))<l.weight.nbytes

def test_shared_image_refiner_exact():
    d=tiny();sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8));direct=mx.random.normal((1,3,32))
    a=sample(d,sc,ref,cap,direct,num_layers=2,steps=3,cache_image=False)
    b=sample(d,sc,ref,cap,direct,num_layers=2,steps=3,cache_image=True)
    assert bool(mx.array_equal(a,b).item())

def test_zero_step_elision_exact():
    d=tiny();sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8))
    a=sample(d,sc,ref,cap,None,num_layers=2,steps=3,skip_zero=False)
    stats={}
    b=sample(d,sc,ref,cap,None,num_layers=2,steps=3,stats=stats)
    assert stats["skipped_zero"]==[3] and stats["model_steps"]==[1,2]
    assert bool(mx.array_equal(a,b).item())

def test_last_block_query_elision():
    d=tiny()
    x=mx.random.normal((1,4,3,4,6));ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8));t=mx.array([.5])
    a=d(x,t,cap,reference=ref);mx.eval(a)
    d.trim_last_block=True
    b=d(x,t,cap,reference=ref);mx.eval(b)
    assert np.allclose(np.asarray(a),np.asarray(b),atol=1e-5)

def test_scaled_fp16_attention_large_values():
    from ming_layer.kernels import scaled_fp16_attention
    q=mx.random.normal((1,2,32,16)).astype(mx.bfloat16)
    k=mx.random.normal((1,2,32,16)).astype(mx.bfloat16)
    v=mx.random.normal((1,2,32,16)).astype(mx.bfloat16)*100000
    a=mx.fast.scaled_dot_product_attention(q,k,v,scale=.25)
    b=scaled_fp16_attention(q,k,v,scale=.25)
    assert bool(mx.all(mx.isfinite(b)).item())
    z=(a-b).astype(mx.float32)
    assert float((mx.sqrt(mx.mean(z*z))/mx.sqrt(mx.mean(a.astype(mx.float32)**2))).item())<.01

def test_cfg_reuse_schedule():
    d=tiny();sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8))
    stats={}
    z=sample(d,sc,ref,cap,None,num_layers=2,steps=8,cfg_reuse=2,cfg_batch=True,stats=stats)
    assert stats['model_steps']==list(range(1,8))
    assert stats['cfg_refresh']==[1,2,4,6,7]
    assert bool(mx.all(mx.isfinite(z)).item())

def test_block_residual_cache():
    from ming_layer.dit import TransformerBlock
    d=tiny()
    d.layers.append(TransformerBlock(32,2,1e-5,True))
    sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8))
    stats={}
    z=sample(d,sc,ref,cap,None,num_layers=2,steps=8,cfg_batch=True,block_cache_threshold=1000,stats=stats)
    logs=stats["block_cache"]["batch"]
    assert [r["step"] for r in logs if r["hit"]]==[3,5]
    assert bool(mx.all(mx.isfinite(z)).item())
    # A full refresh must not change the computation.
    a=sample(d,sc,ref,cap,None,num_layers=2,steps=3,cfg_batch=True)
    b=sample(d,sc,ref,cap,None,num_layers=2,steps=3,cfg_batch=True,block_cache_threshold=1000)
    assert bool(mx.array_equal(a,b).item())

def test_scaled_fp16_projection_large_values():
    import mlx.nn as nn
    from ming_layer.optimization import ScaledFP16Linear
    l=nn.Linear(128,64,bias=False);l.set_dtype(mx.bfloat16)
    f=ScaledFP16Linear(l)
    x=mx.random.normal((2,7,128)).astype(mx.bfloat16)*1000000
    a=l(x);b=f(x)
    assert bool(mx.all(mx.isfinite(b)).item())
    err=mx.sqrt(mx.mean((a.astype(mx.float32)-b.astype(mx.float32))**2))/mx.sqrt(mx.mean(a.astype(mx.float32)**2))
    assert float(err.item())<.01

def test_refinement_init_and_schedule():
    from ming_layer.refinement import resize_latents
    d=tiny();sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8))
    clean=resize_latents(mx.random.normal((1,4,3,2,3)),4,6)
    stats={}
    z=sample(d,sc,ref,cap,None,num_layers=2,steps=8,initial_clean=clean,start_step=5,stats=stats,return_full=True)
    assert stats['model_steps']==[6,7] and stats['skipped_zero']==[8]
    assert z.shape==(1,4,3,4,6)
    assert bool(mx.all(mx.isfinite(z)).item())

def test_chunked_ffn():
    from ming_layer.dit import FeedForward
    f=FeedForward(32,64)
    x=mx.random.normal((2,17,32))
    a=f(x);mx.eval(a)
    f.chunk_size=4
    b=f(x);mx.eval(b)
    assert np.allclose(np.asarray(a),np.asarray(b),atol=1e-5)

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
    sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8))
    result=sample(d,sc,ref,cap,None,num_layers=2,steps=2)
    assert result.shape==(1,4,2,4,6)
    assert bool(mx.all(mx.isfinite(result)).item())

def test_cached_context_exact():
    d=tiny()
    sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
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
    d=tiny();sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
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
    d=tiny();sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8));direct=mx.random.normal((1,3,32))
    a=sample(d,sc,ref,cap,direct,num_layers=2,steps=3,cache_image=False)
    b=sample(d,sc,ref,cap,direct,num_layers=2,steps=3,cache_image=True)
    assert bool(mx.array_equal(a,b).item())

def test_zero_step_elision_exact():
    d=tiny();sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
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
    d=tiny();sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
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
    sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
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
    d=tiny();sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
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

def test_packed_qkv_kernel():
    from ming_layer.kernels import packed_qkv_norm_rope,qk_norm_rope
    x=mx.random.normal((2,37,3*3*128)).astype(mx.bfloat16)
    qw=mx.random.uniform(.1,2.,(128,)).astype(mx.bfloat16)
    kw=mx.random.uniform(.1,2.,(128,)).astype(mx.bfloat16)
    a=mx.random.normal((37,64))
    q,k,v=(t.reshape(2,37,3,128) for t in mx.split(x,3,-1))
    expected=[qk_norm_rope(q,qw,mx.cos(a),mx.sin(a),1e-5),qk_norm_rope(k,kw,mx.cos(a),mx.sin(a),1e-5),v.transpose(0,2,1,3)]
    actual=packed_qkv_norm_rope(x,qw,kw,mx.cos(a),mx.sin(a),1e-5,3)
    assert all(bool(mx.array_equal(a,b).item()) for a,b in zip(expected,actual))

def test_checkpoint_resume_exact(tmp_path):
    from ming_layer.checkpoint import save_checkpoint,load_checkpoint
    d=tiny()
    sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8))
    path=tmp_path/'checkpoint.safetensors'
    def cb(i,z):
        if i==3:save_checkpoint(path,z,i,'test')
    a=sample(d,sc,ref,cap,None,num_layers=2,steps=6,callback=cb)
    z,n=load_checkpoint(path,'test',6)
    b=sample(d,sc,ref,cap,None,num_layers=2,steps=6,start_step=n,resume_latents=z)
    assert bool(mx.array_equal(a,b).item())
    import pytest
    with pytest.raises(ValueError):load_checkpoint(path,'wrong',6)
    with pytest.raises(ValueError):
        sample(d,sc,ref,cap,None,num_layers=2,steps=6,start_step=n,resume_latents=z,cfg_reuse=2)

def test_modulated_rms_norm():
    from ming_layer.kernels import modulated_rms_norm
    mx.random.seed(42)
    for d in (128,3840):
        x=mx.random.normal((2,17,d),dtype=mx.bfloat16)
        w=mx.random.uniform(.1,2.,(d,)).astype(mx.bfloat16)
        m=mx.random.normal((2,1,d),dtype=mx.bfloat16)
        res=mx.random.normal(x.shape,dtype=mx.bfloat16)
        y=mx.fast.rms_norm(x,w,1e-5)*m
        assert bool(mx.array_equal(y,modulated_rms_norm(x,w,m,1e-5)).item())
        assert bool(mx.array_equal(res+y,modulated_rms_norm(x,w,m,1e-5,res)).item())

def test_fused_modulated_block():
    from ming_layer.dit import TransformerBlock
    d=TransformerBlock(128,1,1e-5,True)
    d.set_dtype(mx.bfloat16)
    x=mx.random.normal((2,19,128),dtype=mx.bfloat16)
    ad=mx.random.normal((2,128),dtype=mx.bfloat16)
    ang=mx.random.normal((19,64))
    args=(x,None,mx.cos(ang),mx.sin(ang),ad)
    a=d(*args);mx.eval(a)
    d.fused_mod_norm=True
    b=d(*args);mx.eval(b)
    assert bool(mx.array_equal(a,b).item())

def test_checkpoint_provenance(tmp_path):
    from ming_layer.checkpoint import fingerprint
    path=tmp_path/'conditions.safetensors'
    mx.save_safetensors(str(path),{'cond':mx.ones((1,2,8)),'cond2':mx.ones((1,2,32))})
    report=dict(model='test',source_revision='test',input_sha256='test',prompt='hair',num_layers=2,steps=6,cfg=2.,seed=42,resolution=512,bucket=[416,608],optimization={})
    scheduler=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
    a=fingerprint(report,scheduler,path)
    assert a==fingerprint(report,scheduler,path)
    assert a!=fingerprint(dict(report,prompt='face'),scheduler,path)
    mx.save_safetensors(str(path),{'cond':mx.zeros((1,2,8)),'cond2':mx.ones((1,2,32))})
    assert a!=fingerprint(report,scheduler,path)

def test_streamed_joint_exact():
    from ming_layer.dit import TransformerBlock
    d=tiny();d.layers.append(TransformerBlock(32,2,1e-5,True))
    x=mx.random.normal((1,4,3,4,6));ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8));t=mx.array([.5])
    a=d(x,t,cap,reference=ref);mx.eval(a)
    blocks=list(d.layers)
    d.layers=[]
    d._stream_joint=lambda:iter_generator(blocks)
    d._stream_joint_count=len(blocks)
    b=d(x,t,cap,reference=ref);mx.eval(b)
    assert bool(mx.array_equal(a,b).item())

def iter_generator(blocks):
    yield from blocks

def test_streamed_cfg_pair_exact():
    from ming_layer.dit import TransformerBlock
    d=tiny();d.layers.append(TransformerBlock(32,2,1e-5,True))
    x=mx.random.normal((1,4,3,4,6));ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8));neg=mx.zeros_like(cap);t=mx.array([.5])
    prep=d.prepare_image(x,t,5,ref)
    p=d.prepare_context(cap,None,4,6,4);n=d.prepare_context(neg,None,4,6,4)
    a=d.denoise_prepared(prep,cap,prepared_context=p)
    b=d.denoise_prepared(prep,neg,prepared_context=n)
    mx.eval(a,b)
    blocks=list(d.layers);d.layers=[]
    calls=[]
    def source():
        for i,block in enumerate(blocks):
            calls.append(i);yield block
    d._stream_joint=source;d._stream_joint_count=len(blocks)
    u,v=d.denoise_streamed_pair(prep,p,n)
    assert calls==[0,1]
    assert bool(mx.array_equal(a,u).item()) and bool(mx.array_equal(b,v).item())

def test_vae_conv_halo_tiles():
    from ming_layer.vae import Conv
    mx.random.seed(42)
    for stride,padding,k in [(1,1,3),(2,0,3),(2,1,3),(1,0,1)]:
        c=Conv(16,32,k,stride=stride,padding=padding)
        c.weight=mx.random.normal(c.weight.shape,dtype=mx.bfloat16)
        c.bias=mx.random.normal(c.bias.shape,dtype=mx.bfloat16)
        x=mx.random.normal((1,37,29,16),dtype=mx.bfloat16)
        a=c(x);mx.eval(a)
        c.tile_rows=5
        b=c(x);mx.eval(b)
        assert a.shape==b.shape
        assert bool(mx.array_equal(a,b).item())

def test_streamed_refiners_exact():
    d=tiny()
    x=mx.random.normal((1,4,3,4,6));ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8));t=mx.array([.5])
    a=d(x,t,cap,reference=ref);mx.eval(a)
    nr=list(d.noise_refiner);cr=list(d.context_refiner)
    d.noise_refiner=[];d.context_refiner=[]
    d._stream_noise=lambda:iter_generator(nr)
    d._stream_context=lambda:iter_generator(cr)
    b=d(x,t,cap,reference=ref);mx.eval(b)
    assert bool(mx.array_equal(a,b).item())

def test_cache_frame_guard_catches_small_layer_and_cfg_branch():
    from ming_layer.residual_cache import BlockResidualCache
    # 2 CFG rows, 3 output frames of 4 tokens + reference/caption.
    before=mx.zeros((2,20,8));previous=mx.ones(before.shape)
    change=mx.zeros(before.shape).at[1,4:8,:].add(.8)
    after=previous+change
    for guard in (False,True):
        c=BlockResidualCache(.18,frame_guard=guard)
        c.update(previous,previous,previous,12)
        value,_=c.probe(before,after,12,frame_tokens=4)
        assert c.log[-1]['score']<.18
        assert c.log[-1]['worst_group']>.7
        assert (value is None)==guard

def test_streamed_pair_cache_independent_branches():
    from ming_layer.dit import TransformerBlock
    from ming_layer.residual_cache import BlockResidualCache
    d=tiny();d.layers.append(TransformerBlock(32,2,1e-5,True))
    x=mx.random.normal((1,4,3,4,6));ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8));neg=mx.zeros_like(cap);t=mx.array([.5])
    prep=d.prepare_image(x,t,5,ref)
    p=d.prepare_context(cap,None,4,6,4);n=d.prepare_context(neg,None,4,6,4)
    a=d.denoise_prepared(prep,cap,prepared_context=p);b=d.denoise_prepared(prep,neg,prepared_context=n);mx.eval(a,b)
    blocks=list(d.layers);d.layers=[];calls=[]
    def source():
        for i,block in enumerate(blocks):calls.append(i);yield block
    d._stream_joint=source;d._stream_joint_count=len(blocks)
    caches=[BlockResidualCache(.18,frame_guard=True),BlockResidualCache(.18,frame_guard=True)]
    u,v=d.denoise_streamed_pair(prep,p,n,residual_caches=caches,cache_force=True,cache_step=1)
    assert bool(mx.array_equal(a,u).item()) and bool(mx.array_equal(b,v).item())
    calls.clear()
    u,v=d.denoise_streamed_pair(prep,p,n,residual_caches=caches,cache_step=2)
    assert calls==[0] and all(c.log[-1]['hit'] for c in caches)
    assert np.allclose(np.asarray(a),np.asarray(u),atol=1e-5)
    assert np.allclose(np.asarray(b),np.asarray(v),atol=1e-5)
    # Force one branch to miss, not the other, then share the weight traversal.
    caches[1].first=caches[1].first*100
    caches[0].hits=caches[1].hits=0
    calls.clear()
    u,v=d.denoise_streamed_pair(prep,p,n,residual_caches=caches,cache_step=3)
    assert calls==[0,1] and caches[0].log[-1]['hit'] and not caches[1].log[-1]['hit']
    assert bool(mx.array_equal(b,v).item())

def test_attention_head_chunk():
    from ming_layer.dit import Attention
    from ming_layer.optimization import fuse_block
    a=Attention(384,3);a.set_dtype(mx.bfloat16)
    x=mx.random.normal((2,39,384),dtype=mx.bfloat16)
    angle=mx.random.normal((39,64))
    mask=mx.broadcast_to(mx.arange(39)[None,None,None,:]<37,(2,3,39,39))
    args=(x,mask,mx.cos(angle),mx.sin(angle))
    for q in (None,23):
        a.head_chunk=0;y=a(*args,query_tokens=q);mx.eval(y)
        a.head_chunk=2;z=a(*args,query_tokens=q);mx.eval(z)
        assert bool(mx.array_equal(y,z).item())


def test_cache_consecutive_hit_budget():
    from ming_layer.residual_cache import BlockResidualCache
    before=mx.zeros((2,20,8));after=mx.ones_like(before)
    c=BlockResidualCache(.18,max_hits=2,frame_guard=True)
    c.update(after,after,after,12)
    for i in range(3):
        result,first=c.probe(before,after,12,frame_tokens=4,step=i+1)
        assert (result is not None)==(i<2)
    c.update(first,after,after,12)
    assert c.probe(before,after,12,force=True,step=4,frame_tokens=4)[0] is None
    assert c.probe(before,after,12,step=5,frame_tokens=4)[0] is not None


def test_grouped_cache_full_sequence_and_independent_refresh():
    from ming_layer.dit import TransformerBlock
    from ming_layer.residual_cache import GroupedResidualCache
    d=tiny()
    for _ in range(4):
        d.layers.append(TransformerBlock(32,2,1e-5,True))
    x=mx.random.normal((1,4,3,4,6))
    ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8))
    neg=mx.zeros_like(cap)
    prep=d.prepare_image(x,mx.array([.5]),5,ref)
    p=d.prepare_context(cap,None,4,6,4)
    n=d.prepare_context(neg,None,4,6,4)
    a=d.denoise_prepared(prep,cap,prepared_context=p)
    b=d.denoise_prepared(prep,neg,prepared_context=n)
    mx.eval(a,b)
    blocks=list(d.layers);d.layers=[]
    d._stream_joint=lambda:iter_generator(blocks)
    d._stream_joint_count=len(blocks)
    caches=[GroupedResidualCache(.18,2,len(blocks)) for _ in range(2)]
    u,v=d.denoise_streamed_pair(prep,p,n,grouped_caches=caches,cache_force=True,cache_step=1)
    assert bool(mx.array_equal(a,u).item()) and bool(mx.array_equal(b,v).item())
    assert all(c.calls[-1]['evaluated']==5 for c in caches)
    u,v=d.denoise_streamed_pair(prep,p,n,grouped_caches=caches,cache_step=2)
    assert all(c.calls[-1]['evaluated']==3 for c in caches)
    assert all(c.groups[0].rest.shape[1]==prep[0].shape[1]+p.shape[1] for c in caches)
    np.testing.assert_allclose(np.asarray(a),np.asarray(u),atol=1e-5)
    np.testing.assert_allclose(np.asarray(b),np.asarray(v),atol=1e-5)
    u,v=d.denoise_streamed_pair(prep,p,n,grouped_caches=caches,cache_step=3)
    assert all(c.calls[-1]['evaluated']==5 for c in caches)
    assert bool(mx.array_equal(a,u).item()) and bool(mx.array_equal(b,v).item())


def test_grouped_cache_sample_forced_steps_and_incompatible_modes():
    import pytest
    from ming_layer.dit import TransformerBlock
    d=tiny()
    for _ in range(3):
        d.layers.append(TransformerBlock(32,2,1e-5,True))
    blocks=list(d.layers);d.layers=[]
    d._stream_joint=lambda:iter_generator(blocks)
    d._stream_joint_count=len(blocks)
    ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8))
    sc=json.loads((Path(__file__).resolve().parents[1]/'configs/scheduler/scheduler_config.json').read_text())
    stats={}
    sample(d,sc,ref,cap,None,num_layers=2,steps=8,grouped_cache_threshold=1e6,grouped_cache_size=2,stats=stats)
    for branch in stats['grouped_cache'].values():
        calls=branch['calls']
        assert [c['step'] for c in calls]==stats['model_steps']
        assert all(c['skipped']==0 for c in calls[:2]+calls[-2:])
        assert any(c['skipped']>0 for c in calls[2:-2])
        assert not any(a['skipped'] and b['skipped'] for a,b in zip(calls,calls[1:]))
    with pytest.raises(ValueError):
        sample(d,sc,ref,cap,None,num_layers=2,steps=8,grouped_cache_threshold=.1,cfg_reuse=2)

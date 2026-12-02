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

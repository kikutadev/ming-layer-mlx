import mlx.core as mx
import numpy as np
from ming_layer.dit import TransformerBlock
from ming_layer.token_cache import select_reuse,TokenResidualCache

def test_arbitrary_queries():
    mx.random.seed(42)
    b=TransformerBlock(32,2,1e-5,True)
    x=mx.random.normal((1,19,32));ad=mx.random.normal((1,32))
    cos=mx.cos(mx.random.normal((19,8)));sin=mx.sin(mx.random.normal((19,8)))
    rows=mx.array([0,4,7,15,18])
    mask=mx.array(np.arange(19)%3!=0)[None,None,None,:]
    ref=b(x,mask,cos,sin,ad)
    y=b(x,mask,cos,sin,ad,query_rows=rows)
    np.testing.assert_allclose(np.asarray(ref[:,rows]),np.asarray(y),atol=1e-5,rtol=1e-5)

def test_per_frame_budget_and_refresh():
    s=np.array([.9,.1,.2,.3,.01,.8,.9,.1])
    np.testing.assert_array_equal(select_reuse(s,4,.5,.25),[1,2,4,7])
    b=TransformerBlock(32,2,1e-5,True)
    x=mx.random.normal((1,19,32));ad=mx.random.normal((1,32))
    cos=mx.ones((19,8));sin=mx.zeros((19,8))
    c=TokenResidualCache(.5,.2,1<<20,1)
    ref=c.run(0,b,x,None,cos,sin,ad,16,4,True,1)
    y=c.run(0,b,x,None,cos,sin,ad,16,4,False,2)
    assert c.log[-1]['reused']==8
    np.testing.assert_allclose(np.asarray(ref),np.asarray(y),atol=1e-5,rtol=1e-5)
    z=c.run(0,b,x,None,cos,sin,ad,16,4,False,3)
    assert c.log[-1]['reused']==8
    assert c.log[-1]['age_limited']==8
    np.testing.assert_allclose(np.asarray(ref),np.asarray(z),atol=1e-5,rtol=1e-5)

def test_streamed_sampling_token_cache():
    import json
    from pathlib import Path
    from test_multiframe import tiny,iter_generator
    from ming_layer.sampling import sample
    d=tiny();blocks=list(d.layers);d.layers=[]
    d._stream_joint=lambda:iter_generator(blocks)
    d._stream_joint_count=len(blocks)
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8))
    sc=json.loads(Path('configs/scheduler/scheduler_config.json').read_text())
    stats={}
    z=sample(d,sc,ref,cap,None,num_layers=2,steps=8,token_reuse_fraction=.5,token_reuse_threshold=1e6,token_cache_gib=.01,stats=stats)
    assert mx.all(mx.isfinite(z)).item()
    for log in stats['token_cache'].values():
        assert [r['step'] for r in log]==stats['model_steps']
        assert all(r['reused']==0 for r in log[:2]+log[-2:])
        assert any(r['reused'] for r in log[2:-2])
        assert all(r['max_reused_age']<=1 for r in log)
        assert not log[0]['stored'] and not log[-1]['stored']

def test_selected_rows_with_fused_weights_and_head_chunks():
    from ming_layer.optimization import fuse_block
    b=TransformerBlock(384,3,1e-5,True);b.set_dtype(mx.bfloat16)
    x=mx.random.normal((1,39,384),dtype=mx.bfloat16)
    ad=mx.random.normal((1,256),dtype=mx.bfloat16)
    angle=mx.random.normal((39,64))
    mask=mx.broadcast_to(mx.arange(39)[None,None,None,:]<37,(1,3,39,39))
    args=(x,mask,mx.cos(angle),mx.sin(angle),ad)
    rows=mx.array([0,2,11,21,37])
    expected=b(*args)[:,rows];mx.eval(expected)
    for fused in (False,True):
        if fused:fuse_block(b)
        for chunk in (0,2):
            b.attention.head_chunk=chunk
            actual=b(*args,query_rows=rows);mx.eval(actual)
            assert mx.array_equal(expected,actual).item()

def test_terminal_refresh_drops_cache():
    b=TransformerBlock(32,2,1e-5,True)
    x=mx.random.normal((1,19,32));ad=mx.random.normal((1,32))
    cos=mx.ones((19,8));sin=mx.zeros((19,8))
    c=TokenResidualCache(.5,.2,1<<20,1)
    ref=c.run(0,b,x,None,cos,sin,ad,16,4,True,1)
    assert c.entries
    y=c.run(0,b,x,None,cos,sin,ad,16,4,True,2,store=False)
    assert not c.entries and mx.array_equal(ref,y).item()

def test_resident_and_streamed_pair_token_cache_match():
    import json
    from pathlib import Path
    from test_multiframe import tiny,iter_generator
    from ming_layer.sampling import sample
    d=tiny();ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8))
    sc=json.loads(Path('configs/scheduler/scheduler_config.json').read_text())
    options=dict(num_layers=2,steps=8,token_reuse_fraction=.75,token_reuse_threshold=1e6,token_cache_gib=.01)
    a=sample(d,sc,ref,cap,None,**options)
    blocks=list(d.layers);d.layers=[]
    d._stream_joint=lambda:iter_generator(blocks);d._stream_joint_count=len(blocks)
    b=sample(d,sc,ref,cap,None,**options)
    assert mx.array_equal(a,b).item()

def test_per_token_age_tracks_actual_refreshes():
    b=TransformerBlock(32,2,1e-5,True)
    x=mx.random.normal((1,19,32));ad=mx.random.normal((1,32))
    cos=mx.ones((19,8));sin=mx.zeros((19,8))
    c=TokenResidualCache(.75,.25,1<<20,1,max_age=2)
    ref=c.run(0,b,x,None,cos,sin,ad,16,4,True,1)
    saved=c.entries[0]
    for i in (2,3,4,5):
        y=c.run(0,b,x,None,cos,sin,ad,16,4,False,i)
        np.testing.assert_allclose(np.asarray(ref),np.asarray(y),atol=1e-5,rtol=1e-5)
        state=c.entries[0]
        assert state.age.max()<=2
        assert np.all(state.age[saved.age==2]==0)
        saved=state
    assert [r['reused'] for r in c.log]==[0,12,12,4,12]

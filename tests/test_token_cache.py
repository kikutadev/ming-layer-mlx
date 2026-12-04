import mlx.core as mx
import numpy as np
from ming_layer.dit import TransformerBlock
from ming_layer.token_cache import selected_block,select_reuse,TokenResidualCache

def test_arbitrary_queries():
    mx.random.seed(42)
    b=TransformerBlock(32,2,1e-5,True)
    x=mx.random.normal((1,19,32));ad=mx.random.normal((1,32))
    cos=mx.cos(mx.random.normal((19,8)));sin=mx.sin(mx.random.normal((19,8)))
    rows=mx.array([0,4,7,15,18])
    mask=mx.array(np.arange(19)%3!=0)[None,None,None,:]
    ref=b(x,mask,cos,sin,ad)
    y=selected_block(b,x,mask,cos,sin,ad,rows)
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
    assert c.log[-1]['reused']==0
    assert mx.array_equal(ref,z).item()

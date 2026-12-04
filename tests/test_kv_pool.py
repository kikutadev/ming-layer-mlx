import numpy as np
import mlx.core as mx
from tools.probe_kv_pool import pool, compressed

def test_pool_keeps_reference_and_caption():
    with mx.stream(mx.cpu):
        x=mx.arange(28,dtype=mx.float32).reshape(14,2)
        y=pool(x,1,2,4,2,2)
        np.testing.assert_allclose(np.asarray(y[:2]),[[5,6],[9,10]])
        np.testing.assert_array_equal(np.asarray(y[2:]),np.asarray(x[8:]))

def test_identical_keys_preserve_weighted_softmax():
    with mx.stream(mx.cpu):
        rng=np.random.default_rng(0)
        q=mx.array(rng.normal(size=(10,8)).astype(np.float32))
        k=mx.array(rng.normal(size=(10,8)).astype(np.float32))
        v=mx.array(rng.normal(size=(10,8)).astype(np.float32))
        # first 2x2 grid: keys identical, values may differ
        k=mx.concatenate([mx.broadcast_to(k[:1],(4,8)),k[4:]],axis=0)
        ref=mx.fast.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],scale=8**-.5)[0,0]
        y=compressed(q,k,v,1,2,2,2,2)
        np.testing.assert_allclose(np.asarray(y),np.asarray(ref),atol=1e-6)

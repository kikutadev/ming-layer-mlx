import numpy as np
import mlx.core as mx
from ming_layer.vision import layout,VisionEncoder
from ming_layer.pipeline import studio_to_official,bucket
def test_window_layout():
    cfg=dict(spatial_merge_size=2,window_size=112,patch_size=14,hidden_size=1280,num_heads=16)
    order,tokens,ids,freq=layout((1,10,14),cfg)
    assert sorted(order)==list(range(35))
    assert sorted(tokens)==list(range(140))
    assert np.array_equal(np.sort(np.bincount(ids)),[12,16,48,64])
    assert freq.shape==(140,80)
def test_studio_mapping():
    w={'layers.0.attention.qkv.weight':mx.arange(48).reshape(12,4),'layers.0.attention.out.weight':mx.zeros((4,4)),'x_embedder.weight':mx.zeros((4,2)),'final_layer.linear.bias':mx.zeros((2,))}
    out=studio_to_official(w)
    assert set(out)=={'layers.0.attention.to_q.weight','layers.0.attention.to_k.weight','layers.0.attention.to_v.weight','layers.0.attention.to_out.0.weight','all_x_embedder.2-1.weight','all_final_layer.2-1.linear.bias'}
    assert np.array_equal(np.asarray(out['layers.0.attention.to_k.weight']),np.arange(16,32).reshape(4,4))
def test_buckets():
    assert bucket(1024,1536,512)==(416,608)
    assert bucket(1024,1536,1024)==(832,1248)

def test_experimental_256_bucket():
    from ming_layer.pipeline import config
    assert bucket(1536,1024,256)==tuple(x//2 for x in bucket(1536,1024,512))
    assert all(v%32==0 for shape in config('buckets.json')['512'].values() for v in shape)

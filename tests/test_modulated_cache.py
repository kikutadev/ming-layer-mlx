import mlx.core as mx
from ming_layer.dit import TransformerBlock
from tools.probe_modulated_cache import reconstruct,compare

def test_component_capture_matches_original_bf16():
    b=TransformerBlock(32,2,1e-5,True);b.set_dtype(mx.bfloat16)
    x=mx.random.normal((1,16,32),dtype=mx.bfloat16)
    ad=mx.random.normal((1,32),dtype=mx.bfloat16)
    cos=mx.ones((16,8));sin=mx.zeros((16,8))
    ref=b(x,None,cos,sin,ad)
    y,components=b(x,None,cos,sin,ad,capture_components=True)
    assert mx.array_equal(ref,y).item()
    assert mx.array_equal(y,reconstruct(x,*components)).item()

def test_gate_aware_prediction_tracks_gate_change():
    x=mx.ones((1,8,32),dtype=mx.bfloat16);a=x*2;f=x*3
    ga=mx.full((1,1,32),.25,dtype=mx.bfloat16);gf=ga*2
    y=reconstruct(x,a,f,ga,gf);y1=reconstruct(x,a,f,ga*2,gf*.5)
    rows=compare(x,y,a,f,x,y1,ga*2,gf*.5,4,10)
    assert all(r['gated']['worst_frame_update_rmse']==0 and r['static']['worst_frame_update_rmse']>0 for r in rows)

import mlx.core as mx
import mlx.nn as nn
from ming_layer.student import DirectLayerStudent,latent_loss

def test_student_odd_grid_and_prompt_layer_conditioning():
    mx.random.seed(42)
    m=DirectLayerStudent(width=32,heads=4,max_layers=5,cond_dim=24,channels=4)
    ref=mx.random.normal((1,4,9,11));cond=mx.random.normal((1,6,24))
    y=m(ref,cond,3)
    assert y.shape==(1,4,3,9,11)
    assert bool(mx.all(mx.isfinite(y)).item())
    assert not bool(mx.array_equal(y[:,:,0],y[:,:,1]).item())
    assert not bool(mx.array_equal(y,m(ref,cond*0,3)).item())
    assert m(ref,cond,1).shape==(1,4,1,9,11)

def test_student_trainable():
    m=DirectLayerStudent(width=32,heads=4,max_layers=4,cond_dim=24,channels=4)
    ref=mx.random.normal((1,4,7,9));cond=mx.random.normal((1,8,24))
    teacher=mx.random.normal((1,4,2,7,9))
    loss,grads=nn.value_and_grad(m,lambda model:latent_loss(model(ref,cond,2),teacher))(m)
    from mlx.utils import tree_flatten
    assert float(loss.item())>0
    assert all(bool(mx.all(mx.isfinite(v)).item()) for _,v in tree_flatten(grads))

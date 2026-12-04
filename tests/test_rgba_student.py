import mlx.core as mx
import mlx.nn as nn
from ming_layer.rgba_student import RGBAStudent,loss_rgba,rgba_from_logits,composite,resize_grid

def test_student_rgba_shape_and_gradient():
    m=RGBAStudent(width=24,heads=4,vision_dim=12,cond_dim=16,depth=1)
    rgb=mx.random.uniform(shape=(1,24,40,3));ref=mx.random.normal((1,16,3,5))
    v=mx.random.normal((1,2,3,12));c=mx.random.normal((1,7,16))
    target=mx.random.uniform(shape=(1,3,24,40,4))
    pred=m(rgb,ref,v,c,3)
    assert pred.shape==target.shape
    assert bool(mx.array_equal(pred[...,:3],mx.broadcast_to(rgb[:,None],pred[...,:3].shape)).item())
    loss,grads=nn.value_and_grad(m,lambda model:loss_rgba(model(rgb,ref,v,c,3),target))(m)
    from mlx.utils import tree_flatten
    assert float(loss.item())>0
    assert all(bool(mx.all(mx.isfinite(g)).item()) for _,g in tree_flatten(grads))
    assert float(mx.sum(mx.abs(grads['head']['weight'])).item())>0

def test_loss_penalizes_transparency_collapse():
    target=mx.zeros((1,2,8,8,4))
    target=target.at[:,0,2:4,2:4,:].add(1)
    target=target.at[:,1,...,3].add(1)
    alpha=target[...,3:]
    correct=mx.concatenate([target[...,:3],(alpha*2-1)*10],axis=-1)
    blank=mx.concatenate([target[...,:3],mx.full(alpha.shape,-10.)],axis=-1)
    assert loss_rgba(correct,target).item()<loss_rgba(blank,target).item()
    assert composite(rgba_from_logits(correct)).shape==(1,8,8,4)

def test_resize_exact_grid():
    a=mx.ones((1,2,3,4))
    assert resize_grid(a,7,5).shape==(1,7,5,4)
    assert mx.all(resize_grid(a,7,5)==1).item()

def test_layer_specific_context_and_calibration():
    m=RGBAStudent(width=24,heads=4,vision_dim=12,cond_dim=16,depth=1)
    rgb=mx.random.uniform(shape=(1,16,24,3));ref=mx.random.normal((1,16,2,3))
    v=mx.random.normal((1,2,2,12));c=mx.random.normal((1,7,16))
    lc=mx.random.normal((1,2,16))
    # Neutral initialization intentionally masks dependence until trained.
    m.head.weight=mx.random.normal(m.head.weight.shape)*.01
    y=m(rgb,ref,v,c,2,lc)
    assert not mx.array_equal(y,m(rgb,ref,v,c,2,lc[:,::-1])).item()
    t=mx.zeros_like(y)
    assert mx.isfinite(loss_rgba(y,t,calibrated=True)).item()

def test_global_model_and_visibility_loss():
    from ming_layer.rgba_student import GlobalRGBAStudent,global_loss_rgba,transmittance
    m=GlobalRGBAStudent(width=24,heads=4,fine=16,depth=2,vision_dim=12,cond_dim=16)
    rgb=mx.random.uniform(shape=(1,24,40,3));ref=mx.random.normal((1,16,3,5))
    v=mx.random.normal((1,2,3,12));c=mx.random.normal((1,7,16))
    lc=mx.random.normal((1,3,16));ic=mx.random.normal((1,2,3,16))
    pred=m(rgb,ref,v,c,3,(lc,ic))
    assert pred.shape==(1,3,24,40,4)
    t=mx.array([[[[[1.]]],[[[.5]]],[[[.9]]]]])
    assert mx.array_equal(transmittance(t).reshape(-1),mx.array([1.,0.,0.])).item()
    target=mx.random.uniform(shape=pred.shape)
    l,g=nn.value_and_grad(m,lambda model:global_loss_rgba(model(rgb,ref,v,c,3,(lc,ic)),target))(m)
    from mlx.utils import tree_flatten
    assert mx.isfinite(l).item()
    assert all(mx.all(mx.isfinite(x)).item() for _,x in tree_flatten(g))

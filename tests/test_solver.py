import mlx.core as mx
import pytest
from ming_layer.sampling import ab2_velocity

def test_ab2_integrates_linear_velocity_on_nonuniform_interval():
    # v(t)=2t+3; exact interval mean from t=.25 to t=.65 = 3.9
    v=mx.array([3.5]);prev=mx.array([3.0])
    actual,used=ab2_velocity(v,prev,.4,.25)
    assert used and abs(actual.item()-3.9)<1e-6

def test_ab2_guards_first_or_large_step():
    v=mx.array([5.]);prev=mx.array([3.])
    for old,step,prior in [(None,.1,None),(prev,.5,.1)]:
        actual,used=ab2_velocity(v,old,step,prior)
        assert not used and actual.item()==5.
    with pytest.raises(ValueError):ab2_velocity(v,prev,0,.1)

def test_ab2_constant_velocity_is_euler():
    v=mx.array([1.25, -2.5])
    actual,used=ab2_velocity(v,v,.2,.2)
    assert used and bool(mx.array_equal(actual,v).item())

def test_ab2_sample_schedule_and_isolation():
    import json
    from pathlib import Path
    from test_multiframe import tiny
    from ming_layer.sampling import sample
    from ming_layer.scheduler import FlowMatchEuler
    d=tiny()
    sc=json.loads(Path("research/config/scheduler/scheduler_config.json").read_text())
    ref=mx.random.normal((1,4,4,6));cap=mx.random.normal((1,5,8))
    stats={}
    z=sample(d,sc,ref,cap,None,num_layers=2,steps=8,solver='ab2',stats=stats)
    assert z.shape==(1,4,2,4,6) and bool(mx.all(mx.isfinite(z)).item())
    assert stats['model_steps']==list(range(1,8))
    assert sorted(stats['ab2_steps']+stats['ab2_euler_steps'])==stats['model_steps']
    _,sigmas=FlowMatchEuler(sc).schedule(8,6)
    h=sigmas[:-1]-sigmas[1:]
    expected=[i+1 for i in range(1,7) if float(h[i])/float(h[i-1])<=2]
    assert stats['ab2_steps']==expected
    assert stats['skipped_zero']==[8]
    with pytest.raises(ValueError):sample(d,sc,ref,cap,None,num_layers=2,steps=8,solver='ab2',block_cache_threshold=.18)
    with pytest.raises(ValueError):sample(d,sc,ref,cap,None,num_layers=2,steps=8,solver='ab2',cfg_reuse=2)

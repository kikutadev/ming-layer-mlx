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
    sc=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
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

def test_six_step_shift3_schedule():
    import json
    import numpy as np
    from pathlib import Path
    from ming_layer.scheduler import FlowMatchEuler
    cfg=json.loads(Path("configs/scheduler/scheduler_config.json").read_text())
    _,native=FlowMatchEuler(cfg).schedule(6,988)
    ts,trial=FlowMatchEuler(dict(cfg,shift=3.)).schedule(6,988)
    assert cfg["shift"]==6.
    assert trial.dtype==np.float32 and trial[0]==1. and trial[-1]==trial[-2]==0.
    assert np.count_nonzero(np.diff(trial))==np.count_nonzero(np.diff(native))==5
    assert np.all(np.diff(trial)<=0)
    assert np.max(trial[:-1]-trial[1:])<np.max(native[:-1]-native[1:])
    np.testing.assert_array_equal(ts,trial[:-1]*np.float32(1000))

@pytest.mark.parametrize("shift",[0.,-1.,float("nan"),float("inf")])
def test_pipeline_rejects_invalid_schedule_shift(tmp_path,shift):
    from ming_layer.pipeline import run
    output=tmp_path/"output"
    with pytest.raises(ValueError,match="scheduler_shift"):
        run(tmp_path/"unused.png","test",output,num_layers=1,scheduler_shift=shift)
    assert not output.exists()


def test_guidance_forecast_linear_and_per_frame_guard():
    from ming_layer.sampling import guidance_forecast
    older=mx.ones((1,2,3,2,2))
    last=older*1.1
    y,score=guidance_forecast(last,older,.6,.7,.9,.2)
    assert y is not None and abs(float(y.mean().item())-1.15)<1e-6
    assert score<.1
    last=last.at[:,:,1].add(1.)
    y,score=guidance_forecast(last,older,.6,.7,.9,.2)
    assert y is None and score>.2
    assert guidance_forecast(last,older,.1,.7,.9,1.)[0] is None


def test_guidance_forecast_refresh_schedule():
    import json
    from pathlib import Path
    from test_multiframe import tiny
    from ming_layer.sampling import sample
    d=tiny()
    sc=json.loads(Path('configs/scheduler/scheduler_config.json').read_text())
    ref=mx.random.normal((1,4,4,6))
    cap=mx.random.normal((1,5,8))
    stats={}
    z=sample(d,sc,ref,cap,None,num_layers=2,steps=12,cfg_reuse=2,cfg_extrapolate_threshold=1e6,stats=stats)
    assert bool(mx.all(mx.isfinite(z)).item())
    assert stats['cfg_refresh'][:2]==[1,2] and stats['cfg_refresh'][-2:]==[10,11]
    assert any(x['accepted'] for x in stats['cfg_forecast'])
    assert all((x['step'] in stats['cfg_refresh'])!=x['accepted'] for x in stats['cfg_forecast'])
    with pytest.raises(ValueError):
        sample(d,sc,ref,cap,None,num_layers=2,steps=12,cfg_extrapolate_threshold=.2)

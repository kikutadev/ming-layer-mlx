import mlx.core as mx
import numpy as np
from tools.quick_validate import token_errors,policy_metrics

def test_exact_residual_prediction_and_per_frame_gate():
    x=mx.ones((1,8,32));y=x+1
    x1=x+1;y1=x1+1
    data=token_errors(x,y,x1,y1)
    row=policy_metrics(data,4,10,.5,1.)
    assert row['reused']==4 and row['reuse_fraction']==.4
    assert row['worst_frame_output_rmse']==0
    y1=y1.at[:,4:,:].add(1.)
    row=policy_metrics(token_errors(x,y,x1,y1),4,10,.5,1.)
    assert row['worst_frame_output_rmse']>row['generated_output_rmse']>0

def test_screen_reuses_compact_statistics(tmp_path,monkeypatch):
    import json
    from tools.quick_validate import screen
    x=mx.ones((1,8,32),dtype=mx.bfloat16)
    for i in (1,2):
        mx.save_safetensors(str(tmp_path/f'{i}.safetensors'),dict(x=x*i,y=x*i+1))
    m=dict(scope='test',capture_s=0,frame_tokens=4,files=[dict(file=f'{i}.safetensors',step=i,block=0,branch=0,total=10) for i in (1,2)])
    (tmp_path/'manifest.json').write_text(json.dumps(m))
    a=tmp_path/'first.json';b=tmp_path/'second.json'
    screen(tmp_path,a,[.25,.5],[1.,2.],.02)
    def fail(*args,**kwargs):raise AssertionError('must not reload activations')
    monkeypatch.setattr(mx,'load',fail)
    screen(tmp_path,b,[.25,.5],[1.,2.],.02)
    first=json.loads(a.read_text());second=json.loads(b.read_text())
    assert not first['reused_compact_stats'] and second['reused_compact_stats']
    assert first['policies']==second['policies']

def test_update_error_cannot_be_hidden_by_large_input():
    x=mx.full((1,8,32),1000.)
    data=token_errors(x,x+1,x,x+2)
    row=policy_metrics(data,4,10,.5,1.)
    assert row['worst_frame_output_rmse']<.01
    assert row['worst_frame_update_rmse']>.3

def test_leverage_penalizes_larger_old_residual():
    x=mx.ones((1,8,32));y=x+1
    y=y.at[:,4:].add(3)
    scores,*_=token_errors(x,y,x*1.1,y+.1,'leverage')
    assert np.all(scores[4:]>scores[:4])

def test_trajectory_replay_ages_and_forced_refresh():
    from tools.quick_validate import replay_age_policy
    steps=list(range(1,9));n=8
    m=dict(active_steps=steps,generated_tokens=n,frame_tokens=4,
           files=[dict(block=0,branch=0,step=s,total=10) for s in steps])
    compact={}
    for s in steps:
        for prev in range(max(1,s-3),s):
            compact[f'b0-c0-s{s}-p{prev}']=np.stack([np.zeros(n),np.full(n,.01),np.ones(n),np.ones(n)])
    a=replay_age_policy(compact,m,.75,1.,1)
    b=replay_age_policy(compact,m,.75,1.,2)
    assert [r['reused'] for r in a['blocks']]==[0,0,6,2,6,2,0,0]
    assert [r['reused'] for r in b['blocks']]==[0,0,6,6,2,6,0,0]
    assert b['reuse_fraction']>a['reuse_fraction']
    assert max(r['max_reused_age'] for r in b['blocks'])==2

def test_oracle_ceiling_respects_per_frame_budget():
    from tools.quick_validate import oracle_ceiling
    steps=list(range(1,7));n=8
    m=dict(active_steps=steps,generated_tokens=n,frame_tokens=4,
           files=[dict(block=0,branch=0,step=s,total=10) for s in steps])
    compact={}
    for s in steps:
        for p in range(max(1,s-2),s):
            compact[f'b0-c0-s{s}-p{p}']=np.stack([np.zeros(n),np.full(n,.01),np.ones(n),np.ones(n)])
    row=oracle_ceiling(compact,m,1.,.075,2)
    assert [r['reused'] for r in row['blocks']]==[0,0,4,4,0,0]
    assert abs(row['reuse_fraction']-8/60)<1e-10

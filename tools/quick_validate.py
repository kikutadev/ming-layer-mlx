"""Capture real adjacent native block states once; screen cache policies without DiT.

Capture two updates, or record a compact dense trajectory once for age-policy replay.
Screen is an isolated, teacher-forced block error diagnostic, not image QA.
"""
import argparse, hashlib, inspect, json, math, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from PIL import Image
from ming_layer.token_cache import signature, select_reuse

class Captured(Exception):
    pass

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def capture(source,run,out,*,trajectory=False,max_age=3):
    from ming_layer.pipeline import load_dit,reference_latent,config
    from ming_layer.sampling import sample
    r=json.loads((run/'result.json').read_text())
    assert r['stage']=='generated_pending_visual_qa'
    assert sha(source)==r['input_sha256']
    cond,meta=mx.load(str(run/'conditions.safetensors'),return_metadata=True)
    assert meta['input_sha256']==r['input_sha256'] and meta['prompt']==r['prompt']
    o=r['optimization']
    if r['steps']<3 or r['cfg']<=1 or any(o.get(k) for k in ('dit_bits','fp16_attention','fp16_projections','block_cache_threshold','grouped_cache_threshold','token_reuse_fraction','cfg_extrapolate_threshold','fused_projections','trim_last_block','cfg_batch')) or o.get('cfg_reuse',1)!=1 or o.get('solver','euler')!='euler' or not o.get('skip_zero',True):
        raise ValueError('fixture requires exact, untrimmed BF16 Euler reference with full CFG')
    out.mkdir(parents=True,exist_ok=False)
    mx.set_cache_limit(256<<20)
    start=time.perf_counter()
    ref=reference_latent(Image.open(source),tuple(r['bucket']))
    if trajectory:
        d=load_dit(fused=True,packed_qkv=True)
        d._stream_joint_count=len(d.layers)
        def original():
            yield from d.layers
    else:
        d=load_dit(stream_dit=True,stream_refiners=True,ffn_chunk=o['ffn_chunk'],head_chunk=o.get('head_chunk',0))
        original=d._stream_joint
    blocks={0,d._stream_joint_count//2,d._stream_joint_count-1}
    state={'step':1};files=[];history={};compact={}
    frame=(ref.shape[-2]//d.patch)*(ref.shape[-1]//d.patch)
    n=(r['num_layers']+1)*frame
    class Record:
        def __init__(self,block,i):
            self.block=block;self.i=i;self.branch=0
        def __call__(self,x,mask,cos,sin,ad,**kwargs):
            y=self.block(x,mask,cos,sin,ad,**kwargs);mx.eval(y)
            if self.i in blocks:
                assert self.branch in (0,1)
                name=f's{state["step"]}-b{self.i:02d}-c{self.branch}.safetensors'
                # Store only generated rows for screening. Reference/caption
                # are always fresh; their error is zero in this isolated test.
                arrays={'x':mx.contiguous(x[:,:n]),'y':mx.contiguous(y[:,:n])}
                mx.eval(arrays)
                entry=dict(step=state['step'],block=self.i,branch=self.branch,total=x.shape[1])
                if trajectory:
                    key=(self.i,self.branch)
                    prior=history.setdefault(key,[])
                    for prev,old in prior:
                        tag=f'b{self.i}-c{self.branch}-s{state["step"]}-p{prev}'
                        compact[tag]=np.stack(token_errors(old['x'],old['y'],arrays['x'],arrays['y'])).astype(np.float32)
                    prior.append((state['step'],arrays))
                    del prior[:-max_age]
                    files.append(entry)
                else:
                    mx.save_safetensors(str(out/name),arrays)
                    files.append(dict(file=name,**entry))
                self.branch+=1
            return y
    def stream():
        g=original()
        try:
            for i,b in enumerate(g):yield Record(b,i) if i in blocks else b
        finally:g.close()
    d._stream_joint=stream
    def callback(i,z):
        print('captured exact update',i,'elapsed',round(time.perf_counter()-start,2),flush=True)
        if i==2 and not trajectory:raise Captured()
        state['step']=i+1
    sc=config('scheduler/scheduler_config.json')
    if 'scheduler_shift' in r['optimization']:sc['shift']=r['optimization']['scheduler_shift']
    try:sample(d,sc,ref,cond['cond'],cond['cond2'],num_layers=r['num_layers'],steps=r['steps'],cfg=r['cfg'],seed=r['seed'],callback=callback)
    except Captured:pass
    if trajectory:
        active=sorted({f['step'] for f in files})
        assert len(files)==len(blocks)*2*len(active)
        assert len(active)>=3
        np.savez(out/'trajectory.npz',**compact)
    else:assert len(files)==len(blocks)*4
    manifest=dict(scope='Dense native trajectory, teacher-forced local errors; no propagation' if trajectory else 'Two exact native updates; steps 1 to 2, isolated teacher-forced block screening only',source_sha256=r['input_sha256'],conditions_sha256=sha(run/'conditions.safetensors'),model=r['model'],source_revision=r['source_revision'],mlx_version=mx.__version__,runtime_sha256={p.name:sha(p) for p in sorted((Path(__file__).resolve().parents[1]/'ming_layer').glob('*.py'))},bucket=r['bucket'],seed=r['seed'],steps=r['steps'],cfg=r['cfg'],scheduler=sc,optimization=r['optimization'],frame_tokens=frame,generated_tokens=n,files=files,capture_s=time.perf_counter()-start)
    if trajectory:
        manifest.update(active_steps=active,max_age=max_age,trace_mode='resident_fused_bf16_full_cfg',trace_stats_sha256=sha(out/'trajectory.npz'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('fixture complete',manifest['capture_s'],flush=True)

def token_errors(x0,y0,x1,y1,score_mode="signature"):
    """Exact reconstruction of the existing BF16 residual cache's rounding."""
    prior=(y0.astype(mx.float32)-x0.astype(mx.float32)).astype(x0.dtype)
    pred=(x1.astype(mx.float32)+prior.astype(mx.float32)).astype(x1.dtype).astype(mx.float32)
    true=y1.astype(mx.float32)
    sig0,sig1=signature(x0,x0.shape[1]),signature(x1,x1.shape[1])
    score=mx.mean(mx.abs(sig1-sig0),axis=-1)/mx.maximum(mx.mean(mx.abs(sig0),axis=-1),1e-6)
    if score_mode=="leverage":
        # Penalize changes in tokens whose cached block update is large
        # relative to their previous input. This is a heuristic, not a bound.
        old_power=mx.sum(x0.astype(mx.float32)**2,axis=-1)
        prior_power=mx.sum(prior.astype(mx.float32)**2,axis=-1)
        score=score*mx.sqrt(prior_power/mx.maximum(old_power,1e-12))
    elif score_mode!="signature":
        raise ValueError("unknown score mode")
    err=mx.sum((pred-true)**2,axis=-1)
    power=mx.sum(true**2,axis=-1)
    residual_power=mx.sum((true-x1.astype(mx.float32))**2,axis=-1)
    mx.eval(score,err,power,residual_power)
    return tuple(np.asarray(a[0],dtype=np.float64) for a in (score,err,power,residual_power))

def policy_metrics(data,frame,total,fraction,threshold,*,indices=None):
    score,err,power,residual_power=data
    ix=select_reuse(score,frame,fraction,threshold) if indices is None else indices
    chosen=np.zeros(len(score),bool);chosen[ix]=True
    error=np.where(chosen,err,0.)
    # Generated-row error only; reference/caption always refresh.
    def rel(e,p):return math.sqrt(float(e)/max(float(p),1e-12))
    worst=max(rel(error[i:i+frame].sum(),power[i:i+frame].sum()) for i in range(0,len(score),frame))
    worst_update=max(rel(error[i:i+frame].sum(),residual_power[i:i+frame].sum()) for i in range(0,len(score),frame))
    return dict(worst_frame_update_rmse=worst_update,reused=int(len(ix)),total=int(total),reuse_fraction=float(len(ix)/total),
                generated_output_rmse=rel(error.sum(),power.sum()),worst_frame_output_rmse=worst,
                selected_residual_rmse=rel(error.sum(),residual_power[ix].sum()) if len(ix) else 0.)

def screen(root,report,fractions,thresholds,limit,update_limit=None,score_mode="signature"):
    start=time.perf_counter()
    m=json.loads((root/'manifest.json').read_text())
    policies=[dict(fraction=f,threshold=t,blocks=[]) for f in fractions for t in thresholds]
    pairs={}
    for f in m['files']:pairs.setdefault((f['block'],f['branch']),{})[f['step']]=f
    # Reuse compact per-token statistics across policy sweeps. Invalidate
    # when the numerical scoring implementation or fixture manifest changes.
    key=hashlib.sha256((sha(root/'manifest.json')+inspect.getsource(token_errors)+inspect.getsource(signature)+mx.__version__+score_mode).encode()).hexdigest()
    cache=root/('token-stats.npz' if score_mode=='signature' else 'token-stats-'+score_mode+'.npz')
    compact={}
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            if str(z['key'])==key:compact={k:z[k] for k in z.files if k!='key'}
    reused_stats=bool(compact)
    for (block,branch),pair in sorted(pairs.items()):
        name=f'b{block}-c{branch}'
        if name not in compact:
            a,b=(mx.load(str(root/pair[i]['file'])) for i in (1,2))
            compact[name]=np.stack(token_errors(a['x'],a['y'],b['x'],b['y'],score_mode))
            del a,b
        data=compact[name]
        for p in policies:
            row=policy_metrics(data,m['frame_tokens'],pair[2]['total'],p['fraction'],p['threshold'])
            p['blocks'].append(dict(block=block,branch=branch,**row))
    if not reused_stats:
        tmp=cache.with_suffix('.new.npz')
        np.savez(tmp,key=key,**compact)
        tmp.replace(cache)
    for p in policies:
        rows=p['blocks']
        p['reuse_fraction']=sum(x['reused'] for x in rows)/sum(x['total'] for x in rows)
        p['worst_frame_output_rmse']=max(x['worst_frame_output_rmse'] for x in rows)
        p['worst_frame_update_rmse']=max(x['worst_frame_update_rmse'] for x in rows)
        p['screen_pass']=p['worst_frame_output_rmse']<=limit and p['reuse_fraction']>0 and (update_limit is None or p['worst_frame_update_rmse']<=update_limit)
    policies.sort(key=lambda x:(not x['screen_pass'],-x['reuse_fraction'],x['worst_frame_output_rmse']))
    result=dict(scope=m['scope'],fixture_capture_s=m['capture_s'],screen_s=time.perf_counter()-start,reused_compact_stats=reused_stats,score_mode=score_mode,provisional_worst_frame_rmse_limit=limit,provisional_worst_frame_update_rmse_limit=update_limit,policies=policies)
    report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for p in policies:print(p['fraction'],p['threshold'],round(p['reuse_fraction'],4),round(p['worst_frame_output_rmse'],5),round(p['worst_frame_update_rmse'],5),'pass' if p['screen_pass'] else 'reject')
    print('screen seconds',result['screen_s'],flush=True)


def replay_age_policy(compact,manifest,fraction,threshold,max_age):
    """Teacher-forced replay of last-real-refresh state per token."""
    steps=manifest['active_steps']
    n=manifest['generated_tokens'];frame=manifest['frame_tokens']
    groups={}
    for row in manifest['files']:
        groups.setdefault((row['block'],row['branch']),{})[row['step']]=row['total']
    rows=[]
    for (block,branch),totals in sorted(groups.items()):
        last=np.full(n,steps[0],dtype=np.int32)
        for pos,step in enumerate(steps):
            forced=pos<2 or pos>=len(steps)-2
            if forced:
                last.fill(step)
                rows.append(dict(block=block,branch=branch,step=step,reused=0,total=totals[step],
                                 worst_frame_output_rmse=0.,worst_frame_update_rmse=0.,max_reused_age=0))
                continue
            data=np.zeros((4,n),dtype=np.float64);data[0]=np.inf
            # Actual prior full-refresh step for each row. A cached row
            # retains its original signature and residual, not the last estimate.
            for prev in np.unique(last):
                lag=step-int(prev)
                if lag>max_age:continue
                tag=f'b{block}-c{branch}-s{step}-p{prev}'
                mask=last==prev
                data[:,mask]=compact[tag][:,mask]
            # Denominator must include every row, including age-expired rows.
            reference=compact[f'b{block}-c{branch}-s{step}-p{steps[pos-1]}']
            data[2:]=reference[2:]
            ix=select_reuse(data[0],frame,fraction,threshold)
            metrics=policy_metrics(data,frame,totals[step],fraction,threshold,indices=ix)
            age=int(np.max(step-last[ix])) if len(ix) else 0
            refresh=np.ones(n,bool);refresh[ix]=False;last[refresh]=step
            rows.append(dict(block=block,branch=branch,step=step,max_reused_age=age,**metrics))
    return dict(fraction=fraction,threshold=threshold,max_age=max_age,
        reuse_fraction=sum(r['reused'] for r in rows)/sum(r['total'] for r in rows),
        worst_frame_output_rmse=max(r['worst_frame_output_rmse'] for r in rows),
        worst_frame_update_rmse=max(r['worst_frame_update_rmse'] for r in rows),blocks=rows)


def oracle_ceiling(compact,manifest,limit,update_limit,max_age):
    """Optimistic local ceiling, NOT a realizable policy.

    Choose the lowest true error for each row from every possible previous
    age, even if that row would not have been refreshed in a real rollout.
    Error budgets are per frame. Forced refreshes remain mandatory.
    """
    steps=manifest['active_steps'];frame=manifest['frame_tokens']
    n=manifest['generated_tokens'];rows=[]
    for row in manifest['files']:
        step,block,branch,total=(row[k] for k in ('step','block','branch','total'))
        pos=steps.index(step);count=0
        if 2<=pos<len(steps)-2:
            pairs=[compact[f'b{block}-c{branch}-s{step}-p{prev}'] for prev in steps[:pos] if step-prev<=max_age]
            err=np.minimum.reduce([a[1] for a in pairs]).astype(np.float64)
            power,update=pairs[-1][2:].astype(np.float64)
            for start in range(0,n,frame):
                sl=slice(start,start+frame)
                budget=limit**2*power[sl].sum()
                if update_limit is not None:budget=min(budget,update_limit**2*update[sl].sum())
                count+=int(np.searchsorted(np.cumsum(np.sort(err[sl])),budget,side='right'))
        rows.append(dict(step=step,block=block,branch=branch,reused=count,total=total))
    return dict(scope='Optimistic sampled-block ceiling: true errors known, arbitrary last refresh age, no fraction cap, no propagation, forced first/last two updates',max_age=max_age,reuse_fraction=sum(r['reused'] for r in rows)/sum(r['total'] for r in rows),blocks=rows)


def screen_trajectory(root,report,fractions,thresholds,ages,limit,update_limit):
    start=time.perf_counter()
    m=json.loads((root/'manifest.json').read_text())
    if any(not 1<=a<=m['max_age'] for a in ages):raise ValueError('age exceeds captured trace')
    if sha(root/'trajectory.npz')!=m['trace_stats_sha256']:raise ValueError('trajectory checksum mismatch')
    with np.load(root/'trajectory.npz',allow_pickle=False) as z:
        compact={k:z[k] for k in z.files}
    policies=[]
    for age in ages:
        for f in fractions:
            for t in thresholds:
                row=replay_age_policy(compact,m,f,t,age)
                row['screen_pass']=row['reuse_fraction']>0 and row['worst_frame_output_rmse']<=limit and (update_limit is None or row['worst_frame_update_rmse']<=update_limit)
                policies.append(row)
    policies.sort(key=lambda x:(not x['screen_pass'],-x['reuse_fraction'],x['worst_frame_update_rmse']))
    result=dict(scope=m['scope'],trace_mode=m['trace_mode'],fixture_capture_s=m['capture_s'],
        provisional_worst_frame_rmse_limit=limit,provisional_worst_frame_update_rmse_limit=update_limit,
        policies=policies,oracle_ceiling=oracle_ceiling(compact,m,limit,update_limit,max(ages)),screen_s=time.perf_counter()-start)
    report.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for row in policies[:8]:
        print({k:v for k,v in row.items() if k!='blocks'},flush=True)
    print('screen seconds',result['screen_s'],flush=True)


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    c=sub.add_parser('capture');c.add_argument('source',type=Path);c.add_argument('run',type=Path);c.add_argument('out',type=Path)
    s=sub.add_parser('screen');s.add_argument('fixture',type=Path);s.add_argument('--out',type=Path,required=True);s.add_argument('--fractions',type=float,nargs='+',default=[.25,.5,.75,.9]);s.add_argument('--thresholds',type=float,nargs='+',default=[.05,.1,.2,.25]);s.add_argument('--error-limit',type=float,default=.02)
    s.add_argument('--update-error-limit',type=float);s.add_argument('--score-mode',choices=['signature','leverage'],default='signature')
    c.add_argument('--trajectory',action='store_true');c.add_argument('--max-age',type=int,default=3)
    s.add_argument('--ages',type=int,nargs='+',default=[1,2,3])
    a=p.parse_args()
    if a.mode=='capture':
        if not 1<=a.max_age<=8:raise ValueError('invalid maximum age')
        capture(a.source,a.run,a.out,trajectory=a.trajectory,max_age=a.max_age)
    else:
        if not all(0<f<1 for f in a.fractions) or not all(math.isfinite(t) and t>0 for t in a.thresholds) or not math.isfinite(a.error_limit) or a.error_limit<=0:raise ValueError('invalid screen parameters')
        if a.update_error_limit is not None and (not math.isfinite(a.update_error_limit) or a.update_error_limit<=0):raise ValueError('invalid update error limit')
        mx.set_default_device(mx.cpu)
        if (a.fixture/'trajectory.npz').exists():
            if a.score_mode!='signature':raise ValueError('trajectory contains signature scores only')
            screen_trajectory(a.fixture,a.out,a.fractions,a.thresholds,a.ages,a.error_limit,a.update_error_limit)
        else:screen(a.fixture,a.out,a.fractions,a.thresholds,a.error_limit,a.update_error_limit,a.score_mode)
if __name__=='__main__':main()

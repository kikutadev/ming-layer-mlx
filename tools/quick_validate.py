"""Capture real adjacent native block states once; screen cache policies without DiT.

Capture intentionally stops after two actual updates of the original schedule.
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

def capture(source,run,out):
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
    d=load_dit(stream_dit=True,stream_refiners=True,ffn_chunk=r['optimization']['ffn_chunk'],head_chunk=r['optimization'].get('head_chunk',0))
    original=d._stream_joint
    blocks={0,d._stream_joint_count//2,d._stream_joint_count-1}
    state={'step':1};files=[]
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
                mx.save_safetensors(str(out/name),arrays)
                files.append(dict(file=name,step=state['step'],block=self.i,branch=self.branch,total=x.shape[1]))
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
        if i==2:raise Captured()
        state['step']=i+1
    sc=config('scheduler/scheduler_config.json')
    if 'scheduler_shift' in r['optimization']:sc['shift']=r['optimization']['scheduler_shift']
    try:sample(d,sc,ref,cond['cond'],cond['cond2'],num_layers=r['num_layers'],steps=r['steps'],cfg=r['cfg'],seed=r['seed'],callback=callback)
    except Captured:pass
    assert len(files)==len(blocks)*4
    manifest=dict(scope='Two exact native updates; steps 1 to 2, isolated teacher-forced block screening only',source_sha256=r['input_sha256'],conditions_sha256=sha(run/'conditions.safetensors'),model=r['model'],source_revision=r['source_revision'],mlx_version=mx.__version__,runtime_sha256={p.name:sha(p) for p in sorted((Path(__file__).resolve().parents[1]/'ming_layer').glob('*.py'))},bucket=r['bucket'],seed=r['seed'],steps=r['steps'],cfg=r['cfg'],scheduler=sc,optimization=r['optimization'],frame_tokens=frame,generated_tokens=n,files=files,capture_s=time.perf_counter()-start)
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

def policy_metrics(data,frame,total,fraction,threshold):
    score,err,power,residual_power=data
    ix=select_reuse(score,frame,fraction,threshold)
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

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    c=sub.add_parser('capture');c.add_argument('source',type=Path);c.add_argument('run',type=Path);c.add_argument('out',type=Path)
    s=sub.add_parser('screen');s.add_argument('fixture',type=Path);s.add_argument('--out',type=Path,required=True);s.add_argument('--fractions',type=float,nargs='+',default=[.25,.5,.75,.9]);s.add_argument('--thresholds',type=float,nargs='+',default=[.05,.1,.2,.25]);s.add_argument('--error-limit',type=float,default=.02)
    s.add_argument('--update-error-limit',type=float);s.add_argument('--score-mode',choices=['signature','leverage'],default='signature')
    a=p.parse_args()
    if a.mode=='capture':capture(a.source,a.run,a.out)
    else:
        if not all(0<f<1 for f in a.fractions) or not all(math.isfinite(t) and t>0 for t in a.thresholds) or not math.isfinite(a.error_limit) or a.error_limit<=0:raise ValueError('invalid screen parameters')
        if a.update_error_limit is not None and (not math.isfinite(a.update_error_limit) or a.update_error_limit<=0):raise ValueError('invalid update error limit')
        mx.set_default_device(mx.cpu)
        screen(a.fixture,a.out,a.fractions,a.thresholds,a.error_limit,a.update_error_limit,a.score_mode)
if __name__=='__main__':main()

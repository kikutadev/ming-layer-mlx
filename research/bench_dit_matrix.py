"""Real-image BF16 first Euler step comparisons with OS memory accounting.
Each variant runs in a fresh process. No concurrent MLX jobs.
The first step is part of the standard 12-step schedule, NOT a 1-step schedule.
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
from bench_encoder_matrix import case,process_memory,machine
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
CASES={
 'rgba512':('rgba',512,7),
 'bbox512':('bbox',512,23),
 'rigging512':('rigging',512,123),
 'cafe1024':('cafe',1024,42),
 'poster512':('poster',512,42),
 'portrait1024':('portrait',1024,17),
 'snow512':('snow-village',512,42),
 'greenhouse512':('greenhouse',512,42),
}
MODES={
 'resident':{},
 'stream':dict(stream_dit=True),
 'stream_all':dict(stream_dit=True,stream_refiners=True),
 'resident_fused':dict(fused=True),
 'resident_trim':dict(trim_last_block=True),
 'resident_eval2':dict(eval_interval=2),
 'resident_batch':dict(cfg_batch=True),
 'resident_packed':dict(fused=True,packed_qkv=True),
}
def get_case(name):
    path=ROOT/'gallery/cases'/name
    if (path/'result.json').is_file():
        m=json.loads((path/'result.json').read_text())
        im=path/'original.png'
        assert hashlib.sha256(im.read_bytes()).hexdigest()==m['input_sha256']
        return im,m['prompt'],m['num_layers']
    return case(name)
def worker(name,mode,cond_file,latent_path):
    import mlx.core as mx
    import numpy as np
    from PIL import Image
    from ming_layer.pipeline import bucket,reference_latent,load_dit,config,release
    from ming_layer.sampling import sample
    cname,res,seed=CASES[name];p,prompt,n=get_case(cname);im=Image.open(p)
    size=bucket(im.height,im.width,res)
    mx.set_cache_limit(256<<20)
    data,metadata=mx.load(cond_file,return_metadata=True)
    assert metadata['input_sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
    assert metadata['prompt']==prompt
    mx.reset_peak_memory();ref=reference_latent(im,size)
    reference_peak=mx.get_peak_memory()/2**30
    mx.reset_peak_memory();start=time.monotonic()
    options=dict(MODES[mode]);cfg_batch=options.pop('cfg_batch',False)
    model=load_dit(ffn_chunk=2048,**options)
    load_s=time.monotonic()-start
    load_peak=mx.get_peak_memory()/2**30
    resident=mx.get_active_memory()/2**30
    mem_after_load=process_memory()
    mx.reset_peak_memory();stats={};final=None
    class FirstStepDone(Exception):pass
    def cb(i,z):
        nonlocal final
        assert i==1
        mx.eval(z);final=z
        raise FirstStepDone()
    t=time.monotonic()
    try:
        sample(model,config('scheduler/scheduler_config.json'),ref,data['cond'],data['cond2'],
               num_layers=n,steps=12,cfg=2.,seed=seed,callback=cb,stats=stats,
               cache_context=True,cfg_batch=cfg_batch)
    except FirstStepDone:pass
    assert final is not None
    elapsed=time.monotonic()-t
    peak=mx.get_peak_memory()/2**30;mem=process_memory()
    z=np.array(final)
    if latent_path!='-':np.save(latent_path,z,allow_pickle=False)
    cap_len=data['cond'].shape[1]+data['cond2'].shape[1]
    layout=model._layout(ref.shape[-2],ref.shape[-1],cap_len,n+2)
    out=dict(case=name,mode=mode,seed=seed,resolution=res,bucket=list(size),layers=n,
             joint_tokens=layout['n_img']+layout['img_pad']+cap_len+layout['cap_pad'],
             reference_peak_gib=reference_peak,load_s=load_s,load_peak_gib=load_peak,
             resident_gib=resident,step_s=elapsed,dit_peak_gib=peak,process=mem,after_load=mem_after_load,
             shape=list(z.shape),finite=bool(np.isfinite(z).all()),latent_sha256=hashlib.sha256(z.tobytes()).hexdigest(),stats=stats)
    print('RESULT '+json.dumps(out),flush=True)
    del model,final,ref,data;release()

def encode(name,cond_file):
    from PIL import Image
    import mlx.core as mx
    from ming_layer.pipeline import encode_image
    cname,_,_=CASES[name];image,prompt,_=get_case(cname)
    mx.set_cache_limit(256<<20)
    c,d=encode_image(Image.open(image),prompt);mx.eval(c,d)
    mx.save_safetensors(cond_file,{'cond':c,'cond2':d},metadata={'prompt':prompt,'input_sha256':hashlib.sha256(image.read_bytes()).hexdigest()})

def observed_gpu_jobs():
    # Best-effort detection of the known local generation tools, not an OS
    # GPU occupancy monitor. Record contention rather than claiming isolation.
    import re
    rows=subprocess.check_output(['ps','-ww','-axo','pid=,args='],text=True).splitlines()
    hits=[]
    for row in rows:
        cols=row.strip().split(None,1)
        if len(cols)==2 and 'python' in cols[1].split(None,1)[0].lower() and re.search(r'ming_layer\.pipeline|p-image-oss/generate\.py|mlx.*generate|bench_dit_matrix\.py --worker',cols[1]):
            hits.append(int(cols[0]))
    return hits
def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',nargs=4);p.add_argument('--encode',nargs=2);p.add_argument('--cases',nargs='+',choices=list(CASES),default=['rgba512','bbox512','rigging512'])
    p.add_argument('--modes',nargs='+',choices=list(MODES),default=['resident','stream_all']);p.add_argument('--conditions',type=Path,help='Existing conditions, for one case only');p.add_argument('--report',type=Path);p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args()
    if a.worker:return worker(*a.worker)
    if a.encode:return encode(*a.encode)
    if a.report is None:raise ValueError('report required')
    if a.repeats<1 or len(set(a.modes))!=len(a.modes):raise ValueError('positive repeats and unique modes required')
    if a.report.exists():raise FileExistsError(a.report)
    if a.conditions and len(a.cases)!=1:raise ValueError('conditions requires one case')
    if a.conditions and not a.conditions.is_file():raise FileNotFoundError(a.conditions)
    result=dict(scope='12-step standard schedule, first full CFG Euler step only; same conditions, weights, seed, FFN chunk 2048; fresh processes, inspect observed GPU jobs before/after each worker; no forced OS cache purge',host=machine(),runs=[],failures=[])
    def record():
        t=a.report.with_suffix('.new.json');t.write_text(json.dumps(result,indent=2)+'\n');t.replace(a.report)
    # Reuse one condition file for both modes, remove the temporary cache only after all comparisons.
    base=ROOT/'weights'/'benchmark-conditions';base.mkdir(exist_ok=True)
    for index,name in enumerate(a.cases):
        cname,res,seed=CASES[name];image,prompt,n=get_case(cname)
        cond_path=base/(name+'.safetensors')
        own_cond=not a.conditions
        if a.conditions:cond_path=a.conditions.resolve()
        elif cond_path.exists():raise FileExistsError(str(cond_path))
        proc=subprocess.run([sys.executable,__file__,'--encode',name,str(cond_path)],capture_output=True,text=True) if own_cond else None
        if proc is not None and proc.returncode:
            result['failures'].append(dict(case=name,mode='encode',returncode=proc.returncode,stderr=proc.stderr[-4000:]))
            record();cond_path.unlink(missing_ok=True);continue
        latent_paths=[]
        for rep in range(a.repeats):
            for mode in (a.modes if (index+rep)%2==0 else list(reversed(a.modes))):
                print('START',name,mode,rep,flush=True)
                latent_path=base/(name+'-'+mode+'-'+str(rep)+'.npy')
                if latent_path.exists():raise FileExistsError(latent_path)
                latent_paths.append(latent_path)
                before_jobs=observed_gpu_jobs()
                proc=subprocess.run([sys.executable,__file__,'--worker',name,mode,str(cond_path),str(latent_path)],capture_output=True,text=True)
                after_jobs=observed_gpu_jobs()
                rows=[l[7:] for l in proc.stdout.splitlines() if l.startswith('RESULT ')]
                if proc.returncode or len(rows)!=1:
                    result['failures'].append(dict(case=name,mode=mode,rep=rep,returncode=proc.returncode,stderr=proc.stderr[-4000:],stdout=proc.stdout[-1000:]))
                    record();print('FAIL',name,mode,proc.returncode,flush=True);continue
                r=json.loads(rows[0]);r['rep']=rep;r['observed_other_gpu_pids_before']=before_jobs;r['observed_other_gpu_pids_after']=after_jobs;r['known_contention']=bool(before_jobs or after_jobs);result['runs'].append(r);record()
                print('DONE',name,mode,'step',round(r['step_s'],2),'MLX peak',round(r['dit_peak_gib'],3),'OS peak',round(r['process']['lifetime_peak_footprint_gib'],3),flush=True)
        rows=[r for r in result['runs'] if r['case']==name]
        result.setdefault('exact',{})[name]=len(rows)==a.repeats*len(a.modes) and all(r['latent_sha256']==rows[0]['latent_sha256'] and r['finite'] for r in rows)
        # Numeric agreement with the unmodified resident path, in addition
        # to strict hashes. Separate first-step numerical error from image QA.
        import numpy as np
        if 'resident' in a.modes:
            ref_path=base/(name+'-resident-0.npy')
            if ref_path.is_file():
                ref=np.load(ref_path,allow_pickle=False).astype(np.float64)
                for r in rows:
                    f=base/(name+'-'+r['mode']+'-'+str(r['rep'])+'.npy')
                    if not f.is_file():continue
                    z=np.load(f,allow_pickle=False).astype(np.float64);assert z.shape==ref.shape
                    diff=z-ref
                    r['relative_rmse_to_resident']=float(np.sqrt(np.mean(diff**2))/max(1e-12,np.sqrt(np.mean(ref**2))))
                    r['max_abs_to_resident']=float(np.max(np.abs(diff)))
        record()
        for f in latent_paths:f.unlink(missing_ok=True)
        if own_cond:cond_path.unlink()
    if not any(base.iterdir()):base.rmdir()
if __name__=='__main__':main()

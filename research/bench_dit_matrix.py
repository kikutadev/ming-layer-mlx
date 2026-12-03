"""Real-image BF16 first Euler step comparisons with OS memory accounting.
Each variant runs in a fresh process. No concurrent MLX jobs.
The first step is part of the standard 12-step schedule, NOT a 1-step schedule.
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
from bench_encoder_matrix import case,process_memory
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
CASES={
 'rgba512':('rgba',512,7),
 'bbox512':('bbox',512,23),
 'rigging512':('rigging',512,123),
 'cafe1024':('cafe',1024,42),
 'poster512':('poster',512,42),
 'portrait1024':('portrait',1024,17),
}
def worker(name,mode,cond_file):
    import mlx.core as mx
    import numpy as np
    from PIL import Image
    from ming_layer.pipeline import bucket,reference_latent,load_dit,config,release
    from ming_layer.sampling import sample
    cname,res,seed=CASES[name];p,prompt,n=case(cname);im=Image.open(p)
    size=bucket(im.height,im.width,res)
    mx.set_cache_limit(256<<20)
    data,metadata=mx.load(cond_file,return_metadata=True)
    assert metadata['input_sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
    assert metadata['prompt']==prompt
    mx.reset_peak_memory();ref=reference_latent(im,size)
    reference_peak=mx.get_peak_memory()/2**30
    mx.reset_peak_memory();start=time.monotonic()
    model=load_dit(stream_dit=mode!='resident',stream_refiners=mode=='stream_all',ffn_chunk=2048)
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
               cache_context=mode!='stream_separate')
    except FirstStepDone:pass
    assert final is not None
    elapsed=time.monotonic()-t
    peak=mx.get_peak_memory()/2**30;mem=process_memory()
    z=np.array(final)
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
    cname,_,_=CASES[name];image,prompt,_=case(cname)
    mx.set_cache_limit(256<<20)
    c,d=encode_image(Image.open(image),prompt);mx.eval(c,d)
    mx.save_safetensors(cond_file,{'cond':c,'cond2':d},metadata={'prompt':prompt,'input_sha256':hashlib.sha256(image.read_bytes()).hexdigest()})

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',nargs=3);p.add_argument('--encode',nargs=2);p.add_argument('--cases',nargs='+',choices=list(CASES),default=['rgba512','bbox512','rigging512'])
    p.add_argument('--modes',nargs='+',choices=['resident','stream','stream_all'],default=['resident','stream_all']);p.add_argument('--report',type=Path);p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args()
    if a.worker:return worker(*a.worker)
    if a.encode:return encode(*a.encode)
    if a.report is None:raise ValueError('report required')
    result=dict(scope='12-step standard schedule, first full CFG Euler step only; same conditions, weights, seed, FFN chunk 2048; fresh processes, no overlapping GPU benchmarks; no forced OS cache purge',host=platform.platform(),runs=[],failures=[])
    def record():
        t=a.report.with_suffix('.new.json');t.write_text(json.dumps(result,indent=2)+'\n');t.replace(a.report)
    # Reuse one condition file for both modes, remove the temporary cache only after all comparisons.
    base=ROOT/'weights'/'benchmark-conditions';base.mkdir(exist_ok=True)
    for index,name in enumerate(a.cases):
        cname,res,seed=CASES[name];image,prompt,n=case(cname)
        cond_path=base/(name+'.safetensors')
        if cond_path.exists():raise FileExistsError(str(cond_path))
        proc=subprocess.run([sys.executable,__file__,'--encode',name,str(cond_path)],capture_output=True,text=True)
        if proc.returncode:
            result['failures'].append(dict(case=name,mode='encode',returncode=proc.returncode,stderr=proc.stderr[-4000:]))
            record();continue
        for rep in range(a.repeats):
            for mode in (a.modes if (index+rep)%2==0 else list(reversed(a.modes))):
                print('START',name,mode,rep,flush=True)
                proc=subprocess.run([sys.executable,__file__,'--worker',name,mode,str(cond_path)],capture_output=True,text=True)
                rows=[l[7:] for l in proc.stdout.splitlines() if l.startswith('RESULT ')]
                if proc.returncode or len(rows)!=1:
                    result['failures'].append(dict(case=name,mode=mode,rep=rep,returncode=proc.returncode,stderr=proc.stderr[-4000:],stdout=proc.stdout[-1000:]))
                    record();print('FAIL',name,mode,proc.returncode,flush=True);continue
                r=json.loads(rows[0]);r['rep']=rep;result['runs'].append(r);record()
                print('DONE',name,mode,'step',round(r['step_s'],2),'MLX peak',round(r['dit_peak_gib'],3),'OS peak',round(r['process']['lifetime_peak_footprint_gib'],3),flush=True)
        rows=[r for r in result['runs'] if r['case']==name]
        result.setdefault('exact',{})[name]=len(rows)==a.repeats*len(a.modes) and all(r['latent_sha256']==rows[0]['latent_sha256'] and r['finite'] for r in rows)
        record()
        cond_path.unlink()
    if not any(base.iterdir()):base.rmdir()
if __name__=='__main__':main()

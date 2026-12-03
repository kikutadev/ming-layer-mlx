"""Full-checkpoint first 1024 CFG step, streaming BF16 joint blocks.

This measures a single step, not completed RGBA generation. Timing during
other GPU work is not a controlled comparison.
"""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from PIL import Image
from ming_layer.pipeline import load_dit,reference_latent,config,bucket
from ming_layer.scheduler import FlowMatchEuler
from ming_layer.torch_rng import randn

p=argparse.ArgumentParser()
p.add_argument('--resolution',type=int,choices=[512,1024],default=1024)
p.add_argument('--concurrent',action='store_true')
p.add_argument('--report',type=Path,required=True)
p.add_argument('--resident',action='store_true')
p.add_argument('--pair',action='store_true')
a=p.parse_args()
mx.set_cache_limit(256<<20)
im=Image.open('../living-illustration/assets/original.png')
size=bucket(im.height,im.width,a.resolution)
ref=reference_latent(im,size)
_,c,h,w=ref.shape
data=mx.load('weights/cafe-conditions.safetensors')
mx.reset_peak_memory();t0=time.perf_counter()
d=load_dit(stream_dit=not a.resident,ffn_chunk=2048)
report=dict(scope='real cafe first CFG step, BF16, FFN chunk 2048, shared image refiner, 12-step schedule',bucket=list(size),streamed=not a.resident,concurrent_gpu_work=a.concurrent,load_s=time.perf_counter()-t0,load_peak_gib=mx.get_peak_memory()/2**30,resident_gib=mx.get_active_memory()/2**30,branches={})
report['completed_cfg_step']=False
def record():
    a.report.write_text(json.dumps(report,indent=2)+'\n')
print('load',report,flush=True)
record()
pos=d.encode_condition(data['cond']);neg=d.encode_condition(mx.zeros_like(data['cond']))
pos2=data['cond2'];neg2=mx.zeros_like(pos2)
pctx=d.prepare_context(pos,pos2,h,w,5);nctx=d.prepare_context(neg,neg2,h,w,5)
ts,sigmas=FlowMatchEuler(config('scheduler/scheduler_config.json')).schedule(12,(h//2)*(w//2))
t=mx.array([(1000-float(ts[0]))/1000],dtype=mx.float32)
noise=mx.array(randn((4,c,h,w),42).transpose(1,0,2,3)[None])
x=noise.astype(mx.bfloat16);mx.eval(x,t,pctx,nctx,ref)
mx.reset_peak_memory();t0=time.perf_counter()
prepared=d.prepare_image(x,t,pos.shape[1]+pos2.shape[1],ref)
mx.eval(prepared[0],prepared[1])
report['prepare_s']=time.perf_counter()-t0
report['prepare_peak_gib']=mx.get_peak_memory()/2**30
if a.pair:
    if a.resident:raise ValueError("pair is for streamed weights")
    mx.reset_peak_memory();t0=time.perf_counter()
    vp,vn=d.denoise_streamed_pair(prepared,pctx,nctx);mx.eval(vp,vn)
    report['branches']['pair']=dict(seconds=time.perf_counter()-t0,peak_gib=mx.get_peak_memory()/2**30,finite=bool(mx.all(mx.isfinite(vp)).item() and mx.all(mx.isfinite(vn)).item()),shape=list(vp.shape))
    print('pair',report['branches']['pair'],flush=True)
    record()
else:
    for name,cc,cc2,ctx in [('positive',pos,pos2,pctx),('negative',neg,neg2,nctx)]:
        mx.reset_peak_memory();t0=time.perf_counter()
        o=d.denoise_prepared(prepared,cc,cc2,prepared_context=ctx);mx.eval(o)
        r=dict(seconds=time.perf_counter()-t0,peak_gib=mx.get_peak_memory()/2**30,finite=bool(mx.all(mx.isfinite(o)).item()),shape=list(o.shape))
        report['branches'][name]=r;print(name,r,flush=True);record()
        assert r['finite']
        if name=='positive':vp=o
        else:vn=o
z=noise-float(sigmas[1]-sigmas[0])*(vp+2*(vp-vn));mx.eval(z)
report['finite']=bool(mx.all(mx.isfinite(z)).item())
report['completed_cfg_step']=True
report['cfg_seconds']=report['prepare_s']+sum(v['seconds'] for v in report['branches'].values())
report['peak_gib']=max(report['prepare_peak_gib'],*(v['peak_gib'] for v in report['branches'].values()))
# Store a digest for future exact comparison, not a large intermediate.
import numpy as np,hashlib
report['latent_sha256']=hashlib.sha256(np.array(z).tobytes()).hexdigest()
a.report.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)

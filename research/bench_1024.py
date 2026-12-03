"""First CFG step on the official 1024 bucket using real image, conditions, and weights.
This deliberately does not claim complete 12-step generation or visual quality.
"""
import gc,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from PIL import Image
from ming_layer.pipeline import config,load_dit,reference_latent,bucket
from ming_layer.torch_rng import randn
from ming_layer.scheduler import FlowMatchEuler
mx.set_cache_limit(256<<20)
im=Image.open('../living-illustration/assets/original.png')
size=bucket(im.height,im.width,1024)
mx.reset_peak_memory();start=time.perf_counter()
ref=reference_latent(im,size)
vae=dict(seconds=time.perf_counter()-start,peak_gib=mx.get_peak_memory()/2**30,shape=list(ref.shape))
print('VAE',vae,flush=True)
_,c,h,w=ref.shape
data=mx.load('weights/cafe-conditions.safetensors')
mx.reset_peak_memory();start=time.perf_counter()
d=load_dit()
load=dict(seconds=time.perf_counter()-start,peak_gib=mx.get_peak_memory()/2**30)
pos=d.encode_condition(data['cond']);neg=d.encode_condition(mx.zeros_like(data['cond']));pos2=data['cond2'];neg2=mx.zeros_like(pos2)
p=d.prepare_context(pos,pos2,h,w,5);n=d.prepare_context(neg,neg2,h,w,5)
ts,sigmas=FlowMatchEuler(config('scheduler/scheduler_config.json')).schedule(12,(h//2)*(w//2))
t=mx.array([(1000-float(ts[0]))/1000],dtype=mx.float32)
noise=mx.array(randn((4,c,h,w),42).transpose(1,0,2,3)[None])
x=noise.astype(mx.bfloat16);mx.eval(x,t,p,n,ref)
lay=d._layout(h,w,pos.shape[1]+pos2.shape[1],5)
report=dict(scope='1024 official bucket, 3 export layers + discarded frame + reference, first of 12 steps, sequential BF16 CFG2; not complete generation',bucket=list(size),vae=vae,load=load,tokens=lay['n_img']+lay['img_pad']+p.shape[1],branches={})
print('joint tokens',report['tokens'],flush=True)
for name,cc,cc2,ctx in [('positive',pos,pos2,p),('negative',neg,neg2,n)]:
    mx.reset_peak_memory();start=time.perf_counter()
    o=d(x,t,cc,cc2,ref,prepared_context=ctx);mx.eval(o)
    result=dict(seconds=time.perf_counter()-start,peak_gib=mx.get_peak_memory()/2**30,finite=bool(mx.all(mx.isfinite(o)).item()),shape=list(o.shape))
    report['branches'][name]=result;print(name,result,flush=True)
    assert result['finite']
    if name=='positive':a=o
    else:b=o
z=noise-float(sigmas[1]-sigmas[0])*(a+2*(a-b));mx.eval(z)
report['first_step_finite']=bool(mx.all(mx.isfinite(z)).item())
report['cfg_seconds']=sum(v['seconds'] for v in report['branches'].values())
report['peak_gib']=max(v['peak_gib'] for v in report['branches'].values())
Path('research/dit-1024-first-step.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)

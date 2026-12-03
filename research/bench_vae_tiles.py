"""Real 1024 RGBA reference encode and saved-layer decode, halo row tiling."""
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from PIL import Image
from ming_layer.pipeline import WEIGHTS,config,bucket
from ming_layer.vae_weights import load_vae,configure_vae_tiles
from ming_layer.vae import UpBlock
from bench_encoder_matrix import case,process_memory

p=argparse.ArgumentParser()
p.add_argument('--concurrent',action='store_true')
p.add_argument('--case',choices=['cafe','poster','rigging','rgba','bbox','portrait','greenhouse'],default='cafe')
p.add_argument('--resolution',choices=[512,1024],type=int,default=1024)
p.add_argument('--report',type=Path,required=True)
p.add_argument('--eval-only',action='store_true')
a=p.parse_args()
mx.set_cache_limit(128<<20)
vae=load_vae(WEIGHTS/'vae.safetensors',config('vae/config.json'))
path,_,_=case(a.case);im=Image.open(path)
h,w=bucket(im.height,im.width,a.resolution)
x=mx.array(np.asarray(im.convert('RGBA').resize((w,h),Image.Resampling.BILINEAR),dtype=np.float32)/127.5-1)[None].astype(mx.bfloat16)
if a.case=='cafe' and a.resolution==1024:
    z=mx.load('outputs/cafe-3-bf16-native-1024-s42/latents.safetensors')['latents'][:,:,1].astype(mx.bfloat16)
    latent_source='native 1024 generated person layer'
else:
    z=vae.encode(x);mx.eval(z)
    latent_source='reference image encoded by unchunked VAE'
mx.eval(x,z)
def measure(f):
    gc.collect();mx.clear_cache();mx.reset_peak_memory()
    t=time.perf_counter();y=f();mx.eval(y)
    return y,dict(seconds=time.perf_counter()-t,peak_gib=mx.get_peak_memory()/2**30,finite=bool(mx.all(mx.isfinite(y)).item()))
def error(a,b):
    diff=a.astype(mx.float32)-b.astype(mx.float32)
    return dict(exact=bool(mx.array_equal(a,b).item()),mae=float(mx.mean(mx.abs(diff)).item()),max_abs=float(mx.max(mx.abs(diff)).item()),relative_rmse=float((mx.sqrt(mx.mean(diff*diff))/mx.sqrt(mx.mean(a.astype(mx.float32)**2))).item()))
def rgba(y):return np.rint(np.array(mx.clip(y.astype(mx.float32)*.5+.5,0,1))*255).astype(np.uint8)
results={};base_e=base_d=None
for rows in (0,'eval_resnets') if a.eval_only else (0,128,64):
    configure_vae_tiles(vae,0 if rows=='eval_resnets' else rows)
    if rows=='eval_resnets':
        for m in vae.modules():
            if isinstance(m,UpBlock):m.eval_resnets=True
    e,er=measure(lambda:vae.encode(x))
    d,dr=measure(lambda:vae.decode_latent(z))
    if rows==0:base_e=e;base_d=d
    er['error']=error(base_e,e);dr['error']=error(base_d,d)
    dr['rgba_exact']=bool(np.array_equal(rgba(base_d),rgba(d)))
    dr['rgba_mae']=float(np.abs(rgba(base_d).astype(np.float32)-rgba(d).astype(np.float32)).mean())
    results[str(rows)]=dict(encode=er,decode=dr)
    print(rows,results[str(rows)],flush=True)
    del e,d
report=dict(scope='real VAE reference image and actual latent; not an image quality comparison between denoisers',case=a.case,latent_source=latent_source,image_mode=im.mode,bucket=[h,w],concurrent_gpu_work=a.concurrent,process=process_memory(),modes=results)
a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2),flush=True)

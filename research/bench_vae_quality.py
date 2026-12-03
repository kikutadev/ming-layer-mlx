"""Separate VAE roundtrip error from denoiser error on real cafe layers.
FP32 arithmetic uses the same BF16 checkpoint values, not original FP32 weights.
"""
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from PIL import Image
from ming_layer.pipeline import WEIGHTS,config
from ming_layer.vae_weights import load_vae

root=Path('outputs/cafe-3-bf16-native-1024-s42')
report=json.loads((root/'result.json').read_text())
h,w=report['bucket']
source=Image.open('../living-illustration/assets/original.png').convert('RGBA').resize((w,h),Image.Resampling.BILINEAR)
raw=np.asarray(source)
x=mx.array(raw.astype(np.float32)/127.5-1)[None].astype(mx.bfloat16)
z=mx.load(str(root/'latents.safetensors'))['latents']
box=tuple(round(a*b) for a,b in zip((320/1536,0,930/1536,630/1024),(w,h,w,h)))
mx.set_cache_limit(128<<20)
def rgba(y):
    mx.eval(y)
    return Image.fromarray(np.rint(np.asarray(mx.clip(y[0].astype(mx.float32)*.5+.5,0,1))*255).astype(np.uint8),'RGBA')
def compare(a,b):
    a,b=np.asarray(a,dtype=np.float32),np.asarray(b,dtype=np.float32)
    d=np.abs(a-b)
    return dict(rgb_mae=float(d[...,:3].mean()),alpha_mae=float(d[...,3].mean()),face_rgb_mae=float(d[box[1]:box[3],box[0]:box[2],:3].mean()))
def composite(layers):
    result=Image.new('RGBA',(w,h))
    for im in reversed(layers):result.alpha_composite(im)
    return result
r={'scope':'same actual BF16 VAE checkpoint, BF16 vs FP32 arithmetic on source roundtrip and fixed native 1024 cafe latents; source is not layer ground truth','bucket':[h,w],'face_box':box,'modes':{}}
images={}
for name,dt in [('bf16',mx.bfloat16),('fp32',mx.float32)]:
    gc.collect();mx.clear_cache()
    vae=load_vae(WEIGHTS/'vae.safetensors',config('vae/config.json'),eval_resnets=True)
    vae.set_dtype(dt);mx.eval(vae.parameters())
    mx.reset_peak_memory();start=time.monotonic()
    latent=vae.encode(x.astype(dt));mx.eval(latent)
    rt=rgba(vae.decode_latent(latent))
    layers=[rgba(vae.decode_latent(z[:,:,i].astype(dt))) for i in range(z.shape[2])]
    comp=composite(layers)
    r['modes'][name]={'seconds':time.monotonic()-start,'peak_gib':mx.get_peak_memory()/2**30,'roundtrip':compare(source,rt),'generated_composite':compare(source,comp),'layer_vs_saved':[compare(Image.open(root/f'layer-{i+1:02d}.png').convert('RGBA'),im) for i,im in enumerate(layers)]}
    print(name,r['modes'][name],flush=True)
    images[name]=(rt,comp,layers)
    del vae,latent;gc.collect();mx.clear_cache()
r['between_modes']={'roundtrip':compare(images['bf16'][0],images['fp32'][0]),'generated_composite':compare(images['bf16'][1],images['fp32'][1])}
fw,fh=box[2]-box[0],box[3]-box[1]
board=Image.new('RGB',(3*fw,3*fh),'#555555')
for row,ims in enumerate([[source,images['bf16'][0],images['fp32'][0]],[source,images['bf16'][1],images['fp32'][1]],[images['bf16'][2][0],images['bf16'][2][1],images['fp32'][2][1]]]):
    for col,im in enumerate(ims):
        crop=im.crop(box)
        bg=Image.new('RGBA',crop.size,'#555555');bg.alpha_composite(crop);board.paste(bg.convert('RGB'),(col*fw,row*fh))
board.save(root/'quality-audit.jpg',quality=95)
Path('research/vae-quality-cafe1024.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
print(json.dumps(r,indent=2))

"""End-to-end diagnostic for experimental direct latent weights, not a release."""
import argparse,json,time,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from PIL import Image
from ming_layer.student import DirectLayerStudent
from ming_layer.pipeline import encode_image,reference_latent,config,bucket,load_vae,WEIGHTS,release

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',type=Path,required=True);p.add_argument('--prompt-file',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--layers',type=int,required=True);p.add_argument('--resolution',type=int,choices=[512,1024],default=1024)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    mx.set_cache_limit(512<<20)
    t=time.perf_counter()
    im=Image.open(a.image);prompt=a.prompt_file.read_text().strip();size=bucket(im.height,im.width,a.resolution)
    report=dict(scope='Experimental student with one training example. Fresh condition encoding, source VAE encoding, all native RGBA decoding and PNG write. No quality claim.',input_sha256=hashlib.sha256(a.image.read_bytes()).hexdigest(),prompt=prompt,bucket=list(size),num_layers=a.layers,student_weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest())
    cond,cond2=encode_image(im,prompt,report=report)
    del cond;release()
    t0=time.perf_counter();ref=reference_latent(im,size).astype(mx.float32);mx.eval(ref)
    report['reference_s']=time.perf_counter()-t0
    t0=time.perf_counter();model=DirectLayerStudent();model.load_weights(str(a.weights));mx.eval(model.parameters())
    report['student_load_s']=time.perf_counter()-t0
    t0=time.perf_counter();z=model(ref,cond2.astype(mx.float32),a.layers);mx.eval(z)
    assert bool(mx.all(mx.isfinite(z)).item())
    report['student_s']=time.perf_counter()-t0
    del model,ref,cond2;release()
    t0=time.perf_counter();mx.reset_peak_memory()
    vae=load_vae(WEIGHTS/'vae.safetensors',config('vae/config.json'),eval_resnets=True)
    layers=[]
    for i in range(a.layers):
        y=vae.decode_latent(z[:,:,i].astype(mx.bfloat16));mx.eval(y)
        assert bool(mx.all(mx.isfinite(y)).item())
        rgba=np.rint(np.array(mx.clip(y[0].astype(mx.float32)*.5+.5,0,1))*255).astype(np.uint8)
        layer=Image.fromarray(rgba,'RGBA');layer.save(a.out/f'layer-{i+1:02d}.png');layers.append(layer)
    comp=Image.new('RGBA',layers[0].size)
    for layer in reversed(layers):comp.alpha_composite(layer)
    comp.save(a.out/'composite.png')
    report['decode_and_write_s']=time.perf_counter()-t0
    report['decode_peak_gib']=mx.get_peak_memory()/2**30
    report['total_s']=time.perf_counter()-t
    report['stage']='experimental_unvalidated_output'
    (a.out/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report,flush=True)
if __name__=='__main__':main()

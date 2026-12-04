"""Fresh-input end-to-end timing for the experimental RGBA student."""
import argparse,json,hashlib,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from PIL import Image
from ming_layer.pipeline import encode_image,bucket,config,WEIGHTS,release
from ming_layer.vision import VisionEncoder
from ming_layer.rgba_student import RGBAStudent,GlobalRGBAStudent,rgba_from_logits
from tools.train_rgba_student import features,layer_context

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',type=Path,required=True);p.add_argument('--prompt-file',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--layers',type=int,required=True);p.add_argument('--resolution',type=int,choices=[512,1024],default=1024)
    p.add_argument('--width',type=int,default=192);p.add_argument('--layer-specific',action='store_true');p.add_argument('--global-context',action='store_true');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    mx.set_cache_limit(512<<20);start=time.perf_counter()
    im=Image.open(a.image);prompt=a.prompt_file.read_text().strip()
    size=bucket(im.height,im.width,a.resolution)
    report=dict(scope='Experimental RGBA student; fresh condition and image features, no precomputed target. Not a validated release.',input_sha256=hashlib.sha256(a.image.read_bytes()).hexdigest(),student_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),bucket=list(size),layers=a.layers)
    _,cond=encode_image(im,prompt,report=report)
    t=time.perf_counter()
    v=VisionEncoder.load(WEIGHTS/'vision.safetensors',config('mllm/config.json'))
    rgb,ref,vis=features(im,size,v)
    del v;release()
    report['feature_s']=time.perf_counter()-t
    t=time.perf_counter();model=GlobalRGBAStudent(width=a.width) if a.global_context else RGBAStudent(width=a.width)
    model.load_weights(str(a.weights));mx.eval(model.parameters())
    report['load_s']=time.perf_counter()-t
    mx.reset_peak_memory();t=time.perf_counter()
    c=cond.astype(mx.float32)
    lc=layer_context(im,prompt,c,a.layers,spatial=a.global_context) if a.layer_specific else None
    rgba=rgba_from_logits(model(rgb,ref,vis,c,a.layers,lc))
    mx.eval(rgba);assert bool(mx.all(mx.isfinite(rgba)).item())
    report['predict_s']=time.perf_counter()-t
    report['predict_peak_gib']=mx.get_peak_memory()/2**30
    t=time.perf_counter()
    u=np.rint(np.clip(np.asarray(rgba[0]),0,1)*255).astype(np.uint8)
    comp=Image.new('RGBA',(u.shape[2],u.shape[1]))
    for i in reversed(range(len(u))):
        layer=Image.fromarray(u[i],'RGBA');layer.save(a.out/f'layer-{i+1:02d}.png');comp.alpha_composite(layer)
    comp.save(a.out/'composite.png')
    report['write_s']=time.perf_counter()-t;report['total_s']=time.perf_counter()-start
    report['stage']='experimental_unvalidated_output'
    (a.out/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report,flush=True)

if __name__=='__main__':main()

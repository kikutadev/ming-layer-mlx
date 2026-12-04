"""Frozen Ming feature extraction and full-resolution RGBA supervision.

The development split is kept fixed; no inference-time target access.
"""
import argparse,hashlib,json,random,statistics,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
from PIL import Image
from ming_layer.rgba_student import RGBAStudent,rgba_from_logits,loss_rgba,composite
from ming_layer.pipeline import config,reference_latent,WEIGHTS,release,encode_image
from ming_layer.vision import VisionEncoder,preprocess


def features(image,size,vision):
    h,w=size
    patches,grid=preprocess(image,config('mllm/preprocessor_config.json'))
    v=vision(mx.array(patches),grid)
    s=config('mllm/config.json')['vision_config']['spatial_merge_size']
    v=v.reshape(1,grid[1]//s,grid[2]//s,-1).astype(mx.float32)
    # Official normalized output has unit length; rescale for the trainable head.
    v=v*(v.shape[-1]**.5)
    rgb=mx.array(np.asarray(image.convert('RGB').resize((w,h),Image.Resampling.LANCZOS),dtype=np.float32)/255)[None]
    ref=reference_latent(image,size).astype(mx.float32)
    mx.eval(rgb,ref,v)
    return rgb,ref,v


def load(entry,root,vision):
    source=root/entry['source'];run=root/entry['run']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==entry['source_sha256']
    cond,meta=mx.load(str(run/'conditions.safetensors'),return_metadata=True)
    assert meta['input_sha256']==entry['source_sha256'] and meta['prompt']==entry['prompt']
    rgb,ref,v=features(Image.open(source),entry['bucket'],vision)
    files=sorted(run.glob('layer-*.png'))
    assert len(files)==entry['layers']
    h,w=entry['bucket']
    data=np.stack([np.asarray(Image.open(f).convert('RGBA')) for f in files])
    assert data.shape==(entry['layers'],h,w,4)
    target=mx.array(data)[None] # uint8 storage; cast per update
    c=cond['cond2'].astype(mx.float32)
    mx.eval(target,c)
    return rgb,ref,v,c,entry['layers'],target


def assess(model,sample,save=None):
    *inputs,target=sample
    target=target.astype(mx.float32)/255
    pred=model(*inputs)
    rgba=rgba_from_logits(pred);mx.eval(rgba)
    a,b=rgba[...,3],target[...,3]
    iou=mx.sum(mx.minimum(a,b),axis=(0,2,3))/mx.maximum(mx.sum(mx.maximum(a,b),axis=(0,2,3)),1e-8)
    info=dict(loss=float(loss_rgba(pred,target).item()),soft_alpha_iou=np.asarray(iou).tolist(),
              composite_mae=float(mx.mean(mx.abs(composite(rgba)-composite(target))).item()),
              alpha_mean=np.asarray(mx.mean(a,axis=(0,2,3))).tolist())
    if save:
        save.mkdir(parents=True,exist_ok=True)
        u=np.rint(np.clip(np.asarray(rgba[0]),0,1)*255).astype(np.uint8)
        comp=Image.new('RGBA',(u.shape[2],u.shape[1]))
        for i in reversed(range(len(u))):
            im=Image.fromarray(u[i],'RGBA');im.save(save/f'layer-{i+1:02d}.png');comp.alpha_composite(im)
        comp.save(save/'composite.png')
    return info


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=8);p.add_argument('--width',type=int,default=192)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    a.out.mkdir(parents=True,exist_ok=False)
    entries=json.loads(a.index.read_text())['entries'];train=[e for e in entries if e['fold']=='train'];hold=[e for e in entries if e['fold']=='heldout']
    assert train and hold and not ({x['source_sha256'] for x in train}&{x['source_sha256'] for x in hold})
    mx.random.seed(42);rng=random.Random(42);mx.set_cache_limit(512<<20)
    vision=VisionEncoder.load(WEIGHTS/'vision.safetensors',config('mllm/config.json'))
    samples={}
    for e in entries:
        samples[e['case']]=load(e,root,vision)
        print('features',e['case'],flush=True)
    del vision;release()
    model=RGBAStudent(width=a.width);opt=optim.AdamW(learning_rate=2e-4)
    def loss(m,rgb,ref,v,c,n,y):return loss_rgba(m(rgb,ref,v,c,n),y.astype(mx.float32)/255)
    grad=nn.value_and_grad(model,loss)
    def evaluate(es):return {e['case']:assess(model,samples[e['case']]) for e in es}
    before=evaluate(hold)
    history=[];t=time.perf_counter();mx.reset_peak_memory()
    for epoch in range(a.epochs):
        order=train[:];rng.shuffle(order);values=[]
        for e in order:
            l,g=grad(model,*samples[e['case']]);opt.update(model,g);mx.eval(model.parameters(),opt.state,l)
            value=float(l.item());assert np.isfinite(value)
            values.append(value);print('train',epoch+1,e['case'],round(value,4),flush=True)
        history.append(statistics.mean(values))
        model.save_weights(str(a.out/'student.safetensors'))
        print('epoch',epoch+1,history[-1],'peak',mx.get_peak_memory()/2**30,flush=True)
    peak=mx.get_peak_memory()/2**30
    after={e['case']:assess(model,samples[e['case']],a.out/e['case']) for e in hold}
    report=dict(scope='Fixed development split; actual full RGBA loss, frozen native Ming vision/encoder. Tiny corpus, not generalization evidence.',width=a.width,parameters=sum(x.size for _,x in tree_flatten(model.parameters())),train=[e['case'] for e in train],heldout=[e['case'] for e in hold],epochs=a.epochs,updates=len(train)*a.epochs,before=before,after=after,history=history,train_eval_s=time.perf_counter()-t,training_mlx_peak_gib=peak)
    (a.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report,flush=True)

if __name__=='__main__':main()

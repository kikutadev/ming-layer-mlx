"""Evaluate native-resolution generation or refinement against the *same* coarse decomposition.

The source is not a layer ground truth; alpha IoU measures continuity with
the coarse prediction, not segmentation correctness. Inspect the board before
making a quality decision, especially face and hidden regions.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image

p=argparse.ArgumentParser()
p.add_argument('coarse',type=Path)
p.add_argument('refined',type=Path)
p.add_argument('--source',type=Path,required=True)
p.add_argument('--report',type=Path,required=True)
p.add_argument('--board',type=Path)
p.add_argument('--face-box',nargs=4,type=float,default=[320/1536,0,930/1536,630/1024])
a=p.parse_args()

def load(d):
    report=json.loads((d/'result.json').read_text())
    if report['stage']!='generated_pending_visual_qa':raise ValueError("incomplete run")
    layers=[Image.open(f).convert('RGBA') for f in sorted(d.glob('layer-*.png'))]
    if len(layers)!=report['num_layers']:raise ValueError("layer count mismatch")
    return report,layers,Image.open(d/'composite.png').convert('RGBA')

b,x,c0=load(a.coarse);c,y,c1=load(a.refined)
for key in ('input_sha256','prompt','num_layers','model','source_revision','seed','cfg','steps'):
    if b[key]!=c[key]:raise ValueError(f"mismatch: {key}")
if hashlib.sha256(a.source.read_bytes()).hexdigest()!=b['input_sha256']:raise ValueError('source image provenance mismatch')
if c['resolution']<=b['resolution']:raise ValueError("expected native higher resolution")
w,h=c1.size
if any(im.size!=c1.size for im in y):raise ValueError("refinement layer size mismatch")
box=tuple(round(v*s) for v,s in zip(a.face_box,(w,h,w,h)))
if not(0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):raise ValueError("invalid crop")
src=Image.open(a.source).convert('RGB').resize((w,h),Image.Resampling.LANCZOS)
def rgba_resize(im):return im.convert('RGBa').resize((w,h),Image.Resampling.LANCZOS).convert('RGBA')
def mae(x,y):return float(np.abs(np.asarray(x,dtype=np.float32)-np.asarray(y,dtype=np.float32)).mean())
def composite(layers):
    im=Image.new('RGBA',(w,h))
    for layer in reversed(layers):im.alpha_composite(layer)
    return im
coarse=[rgba_resize(im) for im in x]
c0_up=composite(coarse)
ref=np.asarray(src,dtype=np.float32)
layers=[]
for i,(old,new) in enumerate(zip(coarse,y)):
    u=np.asarray(old.getchannel('A'));v=np.asarray(new.getchannel('A'));m=u>127;n=v>127
    uf=u.astype(np.float32)/255;vf=v.astype(np.float32)/255
    boundary=((u>0)&(u<255))|((v>0)&(v<255))
    union=(m|n).sum()
    soft_union=np.maximum(uf,vf).sum()
    layers.append(dict(layer=i+1,alpha_iou=float((m&n).sum()/union) if union else 1.,
        soft_alpha_iou=float(np.minimum(uf,vf).sum()/soft_union) if soft_union else 1.,
        alpha_mae=mae(u,v),edge_alpha_mae=mae(u[boundary],v[boundary]) if boundary.any() else None,
        premult_rgb_mae=mae(np.asarray(old)[...,:3]*uf[...,None],np.asarray(new)[...,:3]*vf[...,None])))
report=dict(scope='native 1024 warm-start refinement versus upscaled coarse RGBA; not equivalent to full 1024 from noise' if 'refinement' in c else 'native 1024 from noise versus upscaled coarse RGBA; source composite is not individual layer ground truth',coarse_size=list(c0.size),refined_size=list(c1.size),refinement=c.get('refinement'),sampling_stats=c['sampling_stats'],refinement_seconds=c['total_s'],combined_seconds=b['total_s']+c['total_s'] if 'refinement' in c else c['total_s'],peak_gib=c['dit_peak_gib'],layers=layers,face_box=list(box),coarse_to_source_mae=mae(c0_up.convert('RGB'),src),refined_to_source_mae=mae(c1.convert('RGB'),src),coarse_face_mae=mae(c0_up.convert('RGB').crop(box),src.crop(box)),refined_face_mae=mae(c1.convert('RGB').crop(box),src.crop(box)))
a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2))
if a.board:
    # Inspect the full native-size face crop with no extra upscaling, plus
    # smaller views of each layer and the full composition.
    fw,fh=box[2]-box[0],box[3]-box[1]
    tw,th=w//2,h//2
    W=max(fw*3,tw*3);H=fh+th*(len(y)+1)
    board=Image.new('RGB',(W,H),'#444')
    for j,im in enumerate([src,c0_up,c1]):
        board.paste(im.crop(box).convert('RGB'),(j*fw,0))
    for i,(old,new) in enumerate([(c0_up,c1)]+list(zip(coarse,y))):
        for j,im in enumerate([old,new]):
            bg=Image.new('RGBA',im.size,'#555');bg.alpha_composite(im)
            board.paste(bg.convert('RGB').resize((tw,th),Image.Resampling.LANCZOS),((j+1)*tw,fh+i*th))
    board.save(a.board,quality=94)

"""Compare completed runs, preserving the distinction between hidden and visible pixels."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--source',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--board',type=Path);a=p.parse_args()
def load(d):
    report=json.loads((d/'result.json').read_text())
    assert report['stage']=='generated_pending_visual_qa'
    layers=[Image.open(f).convert('RGBA') for f in sorted(d.glob('layer-*.png'))]
    assert len(layers)==report['num_layers']
    return report,layers,Image.open(d/'composite.png').convert('RGBA')
b,x,c0=load(a.baseline);c,y,c1=load(a.candidate)
for key in ('input_sha256','prompt','num_layers','steps','cfg','seed','resolution','bucket'):
    assert b[key]==c[key],key
assert all(i.size==j.size for i,j in zip(x,y))
src=Image.open(a.source).convert('RGB').resize(c0.size,Image.Resampling.LANCZOS)
ref=np.asarray(src,dtype=np.float32)
def mae(u,v):return float(np.abs(u.astype(np.float32)-v.astype(np.float32)).mean())
def premult(im):
    q=np.asarray(im,dtype=np.float32)
    return q[...,:3]*q[...,3:4]/255
layers=[]
for i,(u,v) in enumerate(zip(x,y)):
    ua=np.asarray(u.getchannel('A'));va=np.asarray(v.getchannel('A'));m=ua>127;n=va>127
    union=(m|n).sum();overlap=m&n
    layers.append(dict(layer=i+1,alpha_iou=float(overlap.sum()/max(1,union)),alpha_mae=mae(ua,va),premult_rgb_mae=mae(premult(u),premult(v)),overlap_rgb_mae=mae(np.asarray(u)[overlap,:3],np.asarray(v)[overlap,:3]) if overlap.any() else None))
report=dict(scope='same image/prompt/seed/resolution/steps; prior baseline run versus current combined optimization; timings from separate runs, not a controlled speed comparison',baseline=dict(total_s=b['total_s'],denoise_s=sum(b['step_s']),peak_gib=b['dit_peak_gib']),candidate=dict(total_s=c['total_s'],denoise_s=sum(c['step_s']),peak_gib=c['dit_peak_gib'],load_peak_gib=c.get('dit_load_peak_gib'),resident_gib=c.get('dit_resident_gib')),layers=layers,composite_rgb_mae=mae(np.asarray(c0.convert('RGB')),np.asarray(c1.convert('RGB'))),baseline_to_source_mae=mae(np.asarray(c0.convert('RGB')),ref),candidate_to_source_mae=mae(np.asarray(c1.convert('RGB')),ref))
a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report,indent=2))
if a.board:
    w,h=c0.size;board=Image.new('RGB',(2*w,(len(x)+1)*h),'#4d4d4d')
    for col,ims in enumerate(([c0]+x,[c1]+y)):
        for i,im in enumerate(ims):
            bg=Image.new('RGBA',im.size,'#555555');bg.alpha_composite(im);board.paste(bg.convert('RGB'),(col*w,i*h))
    board.save(a.board,quality=94)

"""Compare completed runs, preserving the distinction between hidden and visible pixels."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from layer_occlusion import layer_occlusion
p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--source',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--board',type=Path);p.add_argument('--compare-steps',action='store_true',help='Allow the step count to differ in matched-input quality sweeps');p.add_argument('--crop',nargs=4,type=float,metavar=('X0','Y0','X1','Y1'),help='Optional normalized ROI for source reconstruction comparison');a=p.parse_args()
def load(d):
    report=json.loads((d/'result.json').read_text())
    assert report['stage']=='generated_pending_visual_qa'
    layers=[Image.open(f).convert('RGBA') for f in sorted(d.glob('layer-*.png'))]
    assert len(layers)==report['num_layers']
    return report,layers,Image.open(d/'composite.png').convert('RGBA')
b,x,c0=load(a.baseline);c,y,c1=load(a.candidate)
for key in ('model','source_revision','input_sha256','prompt','num_layers','steps','cfg','seed','resolution','bucket'):
    if key=='steps' and a.compare_steps:continue
    assert b[key]==c[key],key
assert hashlib.sha256(a.source.read_bytes()).hexdigest()==b['input_sha256'], 'source provenance mismatch'
assert all(i.size==j.size for i,j in zip(x,y))
src=Image.open(a.source).convert('RGBA').convert('RGBa').resize(c0.size,Image.Resampling.LANCZOS).convert('RGBA')
ref=np.asarray(src.convert('RGB'),dtype=np.float32)
def mae(u,v):return float(np.abs(u.astype(np.float32)-v.astype(np.float32)).mean())
def premult(im):
    q=np.asarray(im,dtype=np.float32)
    return q[...,:3]*q[...,3:4]/255
def compare_visible(u,v):
    ua=np.asarray(u.getchannel('A'),dtype=np.float32)
    va=np.asarray(v.getchannel('A'),dtype=np.float32)
    m=ua>127;n=va>127;union=(m|n).sum()
    # Fractional alpha comparison covers thin and translucent details
    # that may never cross a binary segmentation threshold.
    soft_union=np.maximum(ua,va).sum()
    boundary=((ua>0)&(ua<255))|((va>0)&(va<255))
    composited={}
    for name,color in [('dark',(16,16,16,255)),('light',(240,240,240,255))]:
        p=Image.new('RGBA',u.size,color);p.alpha_composite(u)
        q=Image.new('RGBA',v.size,color);q.alpha_composite(v)
        composited[name]=mae(np.asarray(p.convert('RGB')),np.asarray(q.convert('RGB')))
    return dict(
        rgba_exact=bool(np.array_equal(np.asarray(u),np.asarray(v))),
        alpha_iou=float((m&n).sum()/union) if union else 1.,
        soft_alpha_iou=float(np.minimum(ua,va).sum()/soft_union) if soft_union else 1.,
        alpha_mae=mae(ua,va),
        fractional_edge_alpha_mae=mae(ua[boundary],va[boundary]) if boundary.any() else None,
        premult_rgb_mae=mae(premult(u),premult(v)),
        composite_over_background_rgb_mae=composited,
        alpha_coverage_delta=float(n.mean()-m.mean()))
layers=[]
for i,(u,v) in enumerate(zip(x,y)):
    ua=np.asarray(u.getchannel('A'));va=np.asarray(v.getchannel('A'));m=ua>127;n=va>127
    union=(m|n).sum();overlap=m&n
    layers.append(dict(layer=i+1,**compare_visible(u,v),overlap_rgb_mae=mae(np.asarray(u)[overlap,:3],np.asarray(v)[overlap,:3]) if overlap.any() else None))
for row, occlusion in zip(layers, layer_occlusion(x,y)):
    row["occlusion"]=occlusion
report=dict(scope='same image/prompt/seed/resolution/steps; prior baseline run versus current combined optimization; timings from separate runs, not a controlled speed comparison',baseline=dict(total_s=b['total_s'],denoise_s=sum(b['step_s']),peak_gib=b['dit_peak_gib']),candidate=dict(total_s=c['total_s'],denoise_s=sum(c['step_s']),peak_gib=c['dit_peak_gib'],load_peak_gib=c.get('dit_load_peak_gib'),resident_gib=c.get('dit_resident_gib')),layers=layers,composite_rgb_mae=mae(np.asarray(c0.convert('RGB')),np.asarray(c1.convert('RGB'))),baseline_to_source_mae=mae(np.asarray(c0.convert('RGB')),ref),candidate_to_source_mae=mae(np.asarray(c1.convert('RGB')),ref))
if all((d/'latents.safetensors').is_file() for d in (a.baseline,a.candidate)):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    u=np.array(mx.load(str(a.baseline/'latents.safetensors'))['latents'].astype(mx.float32))
    v=np.array(mx.load(str(a.candidate/'latents.safetensors'))['latents'].astype(mx.float32))
    assert u.shape==v.shape
    diff=u.astype(np.float64)-v.astype(np.float64)
    report['latent_comparison']=dict(shape=list(u.shape),exact=bool(np.array_equal(u,v)),
        mae=float(np.abs(diff).mean()),max_abs=float(np.abs(diff).max()),
        relative_rmse=float(np.sqrt(np.mean(diff*diff))/max(1e-12,np.sqrt(np.mean(u.astype(np.float64)**2)))))
report['composite_visible']=compare_visible(c0,c1)
report['baseline_vs_source_visible']=compare_visible(src,c0)
report['candidate_vs_source_visible']=compare_visible(src,c1)
report['source_mode']=Image.open(a.source).mode
if report['source_mode']=='RGBA':
    # Raw hidden RGB is arbitrary for a transparent source.
    del report['baseline_to_source_mae'],report['candidate_to_source_mae']
if a.compare_steps:
    report['scope']='matched input, prompt, seed, CFG and resolution; different step counts and possibly different solvers or execution profiles; not a speed benchmark'
    report['step_counts']=[b['steps'],c['steps']]
if a.crop:
    x0,y0,x1,y1=a.crop
    if not (0<=x0<x1<=1 and 0<=y0<y1<=1):raise ValueError('invalid normalized crop')
    w,h=c0.size
    box=tuple(round(v*s) for v,s in zip(a.crop,(w,h,w,h)))
    report['crop']=dict(box=box,baseline_mae=mae(np.asarray(c0.convert('RGB').crop(box)),np.asarray(src.convert('RGB').crop(box))),candidate_mae=mae(np.asarray(c1.convert('RGB').crop(box)),np.asarray(src.convert('RGB').crop(box))))
report['quality_scope']='Numerical agreement with reference pipeline, not segmentation or hidden-region ground truth. Inspect independent layers for semantic errors.'
a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report,indent=2))
if a.board:
    w,h=c0.size;board=Image.new('RGB',(2*w,(len(x)+1)*h),'#4d4d4d')
    for col,ims in enumerate(([c0]+x,[c1]+y)):
        for i,im in enumerate(ims):
            bg=Image.new('RGBA',im.size,'#555555');bg.alpha_composite(im);board.paste(bg.convert('RGB'),(col*w,i*h))
    board.save(a.board,quality=94)

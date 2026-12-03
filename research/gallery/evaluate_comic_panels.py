"""Rectangular panel control, and optional native RGBA comparison.
The hand-specified rectangles include the artwork interior, not the rounded border.
This is a geometric reference, not semantic segmentation ground truth.
"""
from pathlib import Path
import argparse,hashlib,json,statistics,time
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
# Interior rectangles, measured from the original 2048-square source before inference.
BOXES=((30,26,1010,1010),(1042,26,2022,1010),(30,1038,1010,2018),(1042,1038,2022,2018))
def masks(size):
    w,h=size
    a=np.zeros((5,h,w),dtype=np.uint8)
    for i,box in enumerate(BOXES):
        x0,y0,x1,y1=[round(v*(w if j%2==0 else h)/2048) for j,v in enumerate(box)]
        a[i,y0:y1,x0:x1]=255
    assert np.max(np.count_nonzero(a[:4],axis=0))==1
    a[4]=255-a[:4].max(axis=0)
    return a
def split(source):
    rgb=np.asarray(source.convert('RGB'))
    return [Image.fromarray(np.dstack((rgb,m))) for m in masks(source.size)]
def merge(layers):
    out=Image.new('RGBA',layers[0].size)
    for im in reversed(layers):out.alpha_composite(im)
    return out.convert('RGB')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path);args=parser.parse_args()
    ref=next(x for x in json.loads((ROOT/'research/gallery/reference-cases.json').read_text()) if x['id']=='comic-panels')
    path=ROOT/ref['input'];assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['input_sha256']
    src=Image.open(path).convert('RGB')
    report=dict(scope='Manual fixed rectangular interiors; not automatic panel detection. Timing excludes load, rectangle annotation, disk output, model inference.',input_sha256=ref['input_sha256'],boxes=list(BOXES),sizes=[])
    for size in [(512,512),src.size]:
        im=src.resize(size,Image.Resampling.LANCZOS)
        durations=[]
        for _ in range(7):
            t=time.perf_counter();layers=split(im);out=merge(layers);durations.append(time.perf_counter()-t)
            assert out.tobytes()==im.tobytes()
        report['sizes'].append(dict(size=list(size),median_s=statistics.median(durations),runs_s=durations,exact_recompose=True))
    if args.run:
        r=json.loads((args.run/'result.json').read_text());assert r['stage']=='generated_pending_visual_qa' and r['num_layers']==5 and r['input_sha256']==ref['input_sha256']
        layers=[Image.open(args.run/f'layer-{i:02}.png').convert('RGBA') for i in range(1,6)]
        target=masks(layers[0].size)/255
        pred=np.stack([np.asarray(x)[...,3]/255 for x in layers])
        # Compare the visible contribution of each layer, not hidden RGB.
        visible=[];trans=np.ones(pred.shape[1:])
        for a in pred:
            visible.append(a*trans);trans*=1-a
        rows=[]
        for i,(a,b) in enumerate(zip(target,visible)):
            union=np.maximum(a,b).sum()
            rows.append(dict(layer=i+1,visible_soft_iou=float(np.minimum(a,b).sum()/union) if union else None,alpha_outside=float((b*(1-a)).sum()/max(b.sum(),1e-12))))
        report['model']=dict(total_s=r['total_s'],layers=rows,size=list(layers[0].size))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

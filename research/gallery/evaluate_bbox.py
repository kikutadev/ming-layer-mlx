"""Check location agreement, not segmentation accuracy, for official bbox prompts."""
import json,re,argparse
from pathlib import Path
import numpy as np
from PIL import Image
def evaluate(run):
 r=json.loads((run/'result.json').read_text())
 boxes=[list(map(int,x.split(','))) for x in re.findall(r'bbox \[([\d, ]+)\]',r['prompt'])]
 assert len(boxes)==r['num_layers']-1
 rows=[]
 for i,b in enumerate(boxes,1):
  a=np.asarray(Image.open(run/f'layer-{i:02d}.png').convert('RGBA'))[...,3]
  h,w=a.shape;m=a>=128
  ys,xs=np.where(m)
  x0,y0,x1,y1=np.array(b)*np.array([w,h,w,h])/1000
  rect=(np.arange(w)[None,:]>=x0)&(np.arange(w)[None,:]<x1)&(np.arange(h)[:,None]>=y0)&(np.arange(h)[:,None]<y1)
  inside=int((m&rect).sum())
  pred=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)] if len(xs) else None
  norm=(np.array(pred)/np.array([w,h,w,h])*1000).tolist() if pred else None
  rows.append(dict(layer=i,requested=b,actual_alpha128_bbox=norm,opaque_pixels=int(m.sum()),foreground_inside_requested_fraction=inside/max(1,int(m.sum())),weak_alpha_fraction=float(((a>0)&(a<8)).mean())))
 return dict(method='Foreground pixels alpha >=128 inside requested rectangle; not mask IoU or hidden-area ground truth.',layers=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();print(json.dumps(evaluate(a.run),indent=2))

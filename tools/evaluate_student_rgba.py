"""Compare complete native RGBA predictions, including hidden RGB and alpha."""
import argparse,json,statistics
from pathlib import Path
import numpy as np
from PIL import Image


def read_layers(root,n):
    imgs=[np.asarray(Image.open(root/f'layer-{i:02d}.png').convert('RGBA'),dtype=np.float32)/255
          for i in range(1,n+1)]
    if len({x.shape for x in imgs})!=1:raise ValueError('layer shape mismatch')
    return np.stack(imgs)


def transmittance(alpha):
    return np.concatenate([np.ones_like(alpha[:1]),np.cumprod(1-alpha,axis=0)[:-1]],axis=0)


def iou(a,b):
    den=float(np.maximum(a,b).sum())
    return float(np.minimum(a,b).sum()/den) if den else None


def metrics(target,pred):
    if target.shape!=pred.shape:raise ValueError('prediction shape mismatch')
    a=target[...,3];p=pred[...,3]
    t,pt=transmittance(a),transmittance(p)
    v,pv=a*t,p*pt;h,ph=a*(1-t),p*(1-pt)
    error=np.abs(target[...,:3]-pred[...,:3]).mean(axis=-1)
    rows=[]
    for i in range(len(a)):
        mass=float(h[i].sum())
        # Hidden RGB error uses the teacher's actual occupied hidden pixels,
        # not the prediction's alpha, which could otherwise game the metric.
        rows.append(dict(layer=i+1,alpha_iou=iou(a[i],p[i]),visible_iou=iou(v[i],pv[i]),
                         hidden_alpha_iou=iou(h[i],ph[i]) if mass>1 else None,
                         hidden_rgb_mae=float((error[i]*h[i]).sum()/mass) if mass>1 else None,
                         hidden_target_fraction=float(h[i].mean()),
                         visible_rgb_mae=float((error[i]*v[i]).sum()/v[i].sum()) if v[i].sum()>1 else None))
    return rows


def evaluate(index,run):
    out={}
    for e in index['entries']:
        if e['fold']!='heldout':continue
        name=e['case'];n=e['layers']
        out[name]=metrics(read_layers(Path(e['run']),n),read_layers(run/name,n))
    return out


def summary(cases):
    def avg(values):return statistics.mean(values) if values else None
    def aggregate(names,field,exclude_bg):
        return avg([x for name in names if (x:=avg([r[field] for r in (cases[name][:-1] if exclude_bg else cases[name]) if r[field] is not None])) is not None])
    out={}
    for domain,names in [('ming',[k for k in cases if not k.startswith('prism-')]),('prism',[k for k in cases if k.startswith('prism-')])]:
        out[domain]=dict(cases=len(names),foreground_alpha_iou=aggregate(names,'alpha_iou',True),
                         foreground_visible_iou=aggregate(names,'visible_iou',True),
                         foreground_hidden_rgb_mae=aggregate(names,'hidden_rgb_mae',True),
                         background_hidden_rgb_mae=avg([cases[k][-1]['hidden_rgb_mae'] for k in names if cases[k][-1]['hidden_rgb_mae'] is not None]))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();cases=evaluate(json.loads(args.index.read_text()),args.run)
    r=dict(scope='Quantized PNGs on fixed development sources. Mean per-case foreground metrics exclude final background; hidden RGB uses teacher transmittance and alpha. Teacher is not ground truth for Ming cases.',summary=summary(cases),cases=cases)
    args.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps(r['summary'],indent=2))

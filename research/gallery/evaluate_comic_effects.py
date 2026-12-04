"""Inspect a comic panel's independently editable native layers.

ROIs are chosen from the original, prior to inference. They are diagnostic
interiors, not full object masks or ground truth for hidden regions.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
# Source is 1024x1024. These boxes avoid most visible object boundaries.
REGIONS={
    'sound_effect': (650,190,973,350),
    'kitten_face': (330,245,530,455),
    'yarn_ball': (770,580,930,735),
    'clean_wall': (255,45,600,150),
    'floor': (300,835,600,955),
}
NAMES=['Effect','Kitten','Yarn','Background']
# Chosen from original and four-layer review before five-layer inference.
# Interior shadow patches avoid the kitten and yarn silhouettes.
SHADOW_REGIONS={
 'kitten_shadow':(150,710,340,770),
 'yarn_shadow':(735,870,860,920),
 'unshadowed_floor':(400,950,580,990),
}
def composite(layers, omit=(), bg=(0,0,0,0)):
    out=Image.new('RGBA',layers[0].size,bg)
    for i in reversed(range(len(layers))):
        if i not in omit:out.alpha_composite(layers[i])
    return out

def diagnostics(layers,source):
    rgba=np.stack([np.asarray(x) for x in layers])
    a=rgba[...,3]/255.
    t=np.ones(a.shape[1:])
    visible=[]
    for x in a:
        visible.append(x*t);t*=1-x
    v=np.stack(visible)
    w,h=layers[0].size
    base=np.asarray(composite(layers).convert('RGB'),dtype=float)
    source=np.asarray(source.resize((w,h),Image.Resampling.LANCZOS),dtype=float)
    rows={}
    for name,box in REGIONS.items():
        x0,y0,x1,y1=[round(x*(w if i%2==0 else h)/1024) for i,x in enumerate(box)]
        region=np.s_[y0:y1,x0:x1]
        rows[name]=dict(source_box=box,raw_alpha=a[:,region[0],region[1]].mean(axis=(1,2)).tolist(),
                        visible_alpha=v[:,region[0],region[1]].mean(axis=(1,2)).tolist(),
                        source_rgb_mae=float(np.abs(base[region]-source[region]).mean()))
    return rows

def shadow_diagnostics(layers,original):
    w,h=layers[0].size
    src=np.asarray(original.resize((w,h),Image.Resampling.LANCZOS),dtype=float)
    merged=np.asarray(composite(layers).convert('RGB'),dtype=float)
    lum=np.array([.2126,.7152,.0722])
    rows={}
    for name,box in SHADOW_REGIONS.items():
        x0,y0,x1,y1=[round(x*(w if i%2==0 else h)/1024) for i,x in enumerate(box)]
        r=np.s_[y0:y1,x0:x1]
        a,b=src[r]@lum,merged[r]@lum
        row=dict(source_box=box,source_luma=float(a.mean()),composite_luma=float(b.mean()),
                 signed_luma_error=float((b-a).mean()),luma_mae=float(np.abs(b-a).mean()))
        if len(layers)==5:
            no_shadow=np.asarray(composite(layers,omit=[3]).convert('RGB'),dtype=float)[r]@lum
            row.update(shadow_alpha=float(np.asarray(layers[3])[r][...,3].mean()/255),
                       shadow_darkening=float((no_shadow-b).mean()))
        rows[name]=row
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args()
    run=args.run
    ref=next(x for x in json.loads((ROOT/'research/gallery/reference-cases.json').read_text()) if x['id']=='comic-effects')
    source=ROOT/ref['input'];r=json.loads((run/'result.json').read_text())
    assert r['stage']=='generated_pending_visual_qa' and r['num_layers'] in (4,5)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==ref['input_sha256']==r['input_sha256']
    original=Image.open(source).convert('RGB')
    layers=[Image.open(run/f'layer-{i:02d}.png').convert('RGBA') for i in range(1,r['num_layers']+1)]
    assert all(im.size==layers[0].size for im in layers)
    merged=composite(layers)
    assert merged.tobytes()==Image.open(run/'composite.png').convert('RGBA').tobytes()
    out=run/'comic-review';out.mkdir(exist_ok=True)
    panels=[('Original',original),('All layers',merged)]
    names=NAMES if len(layers)==4 else NAMES[:3]+['Cast shadows','Background']
    for i,n in enumerate(names):
        panels.append((n,composite(layers,omit=[j for j in range(len(layers)) if j!=i],bg='#777777')))
    for i,n in enumerate(names[:-1]):panels.append((n+' removed',composite(layers,omit=[i])))
    size=320;board=Image.new('RGB',(size*3,(size+24)*((len(panels)+2)//3)),'#eeeeee');draw=ImageDraw.Draw(board)
    for i,(n,im) in enumerate(panels):
        x=i%3*size;y=i//3*(size+24);draw.text((x+4,y+4),n,fill='black')
        board.paste(im.convert('RGB').resize((size,size),Image.Resampling.LANCZOS),(x,y+24))
    board.save(out/'qa.jpg',quality=94)
    report=dict(scope='Preselected original ROIs, source-over visibility, not ground-truth masks. All native RGBA kept.',size=list(layers[0].size),regions=diagnostics(layers,original),shadow_regions=shadow_diagnostics(layers,original),total_s=r['total_s'],denoise_s=sum(r['step_s']),peak_gib=r['dit_peak_gib'])
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

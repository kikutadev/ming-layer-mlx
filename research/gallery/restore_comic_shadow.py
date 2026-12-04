"""Manual-region, source-guided shadow recovery from a finished 4-layer panel.
Not native model output, not automatic shadow detection or hidden shadow recovery.
"""
from pathlib import Path
import json,time,statistics
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from evaluate_comic_effects import composite,shadow_diagnostics
ROOT=Path(__file__).resolve().parents[2]
# Loose polygons from the visible shadows in the original 1024px panel.
POLYGONS=[[(15,620),(170,575),(410,620),(610,720),(610,810),(440,895),(80,810),(15,755)],
          [(585,840),(720,805),(900,795),(985,880),(955,975),(700,980),(585,920)]]
def estimate(source,layers):
    w,h=layers[0].size
    src=np.asarray(source.resize((w,h),Image.Resampling.LANCZOS),dtype=float)
    base=np.asarray(composite(layers).convert('RGB'),dtype=float)
    lum=np.array([.2126,.7152,.0722])
    # Fit darkening in visible floor pixels only, with a smooth envelope.
    region=Image.new('L',(w,h));draw=ImageDraw.Draw(region)
    for poly in POLYGONS:draw.polygon([(round(x*w/1024),round(y*h/1024)) for x,y in poly],fill=255)
    envelope=np.asarray(region.filter(ImageFilter.GaussianBlur(5)),dtype=float)/255
    trans=np.ones((h,w))
    for im in layers[:-1]:trans*=1-np.asarray(im)[...,3]/255.
    valid=(trans>.97).astype(float)
    ratio=np.clip(1-(src@lum)/np.maximum(base@lum,1),0,.9)
    def blur(x):return np.asarray(Image.fromarray(np.uint8(np.rint(x*255))).filter(ImageFilter.GaussianBlur(3)),dtype=float)/255
    # Normalized smoothing avoids learning dark fur or lettering at boundaries.
    weight=blur(valid)
    alpha=np.clip(blur(ratio*valid)/np.maximum(weight,.01),0,.9)*envelope*np.minimum(weight/.15,1)
    rgba=np.zeros((h,w,4),dtype=np.uint8);rgba[...,3]=np.rint(alpha*255).astype(np.uint8)
    return Image.fromarray(rgba)
def main():
    run=ROOT/'outputs/gallery-comic-effects-4-bf16-512-s42'
    original=Image.open(ROOT/'outputs/inputs/gallery/comic-effects.png').convert('RGB')
    layers=[Image.open(run/f'layer-{i:02d}.png').convert('RGBA') for i in range(1,5)]
    timings=[]
    for _ in range(7):
        t=time.perf_counter();shadow=estimate(original,layers);stack=layers[:3]+[shadow,layers[-1]];merged=composite(stack);timings.append(time.perf_counter()-t)
    out=run/'shadow-recovery';out.mkdir(exist_ok=True)
    shadow.save(out/'shadow.png');merged.save(out/'composite.png')
    a=np.asarray(original.resize(merged.size,Image.Resampling.LANCZOS),dtype=float)
    b=np.asarray(composite(layers).convert('RGB'),dtype=float);c=np.asarray(merged.convert('RGB'),dtype=float)
    mask=np.asarray(shadow)[...,3]
    assert np.array_equal(b[mask==0],c[mask==0])
    report=dict(scope='Manual source-guided approximate shadow from existing native 4-layer output. Black alpha, sRGB, estimated from visible floor, smoothly extended at nearby boundaries; no inference or reliable hidden shadow recovery. Timing excludes I/O and annotation.',polygons=POLYGONS,
                size=list(merged.size),median_s=statistics.median(timings),samples_s=timings,
                source_rgb_mae=[float(np.abs(a-b).mean()),float(np.abs(a-c).mean())],
                baseline=shadow_diagnostics(layers,original),candidate=shadow_diagnostics(stack,original),
                zero_alpha_unchanged=True)
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    board=Image.new('RGB',(512*3,512))
    for i,im in enumerate([original.resize((512,512)),composite(layers),merged]):board.paste(im.convert('RGB'),(i*512,0))
    board.save(out/'qa.jpg',quality=94)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

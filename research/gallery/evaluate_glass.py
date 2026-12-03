"""Review native glass layers and compositing sensitivity; not optical ground truth."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
# Coordinates selected from the original 1254x1254 photograph, before inspecting output.
REGIONS={
 'clear_left':(420,505,515,575),
 'clear_center':(535,510,585,575),
 'clear_right':(725,510,780,575),
 'liquid':(625,805,710,875),
 'label_interior':(485,620,705,760),
 'cap_interior':(530,220,710,380),
 'far_background':(990,450,1110,650),
 'floor_shadow':(940,1060,1100,1135),
}
def composite(layers,include=None,bg=None):
    result=Image.new('RGBA',layers[0].size,bg or (0,0,0,0))
    for i in reversed(range(len(layers))):
        if include is None or i in include: result.alpha_composite(layers[i])
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
    run=a.run; meta=json.loads((run/'result.json').read_text())
    source=ROOT/'inputs/gallery/glass-perfume.png'
    assert meta['stage']=='generated_pending_visual_qa' and meta['num_layers']==5
    assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['input_sha256']
    layers=[Image.open(run/f'layer-{i:02d}.png').convert('RGBA') for i in range(1,6)]
    w,h=layers[0].size; assert all(x.size==(w,h) for x in layers)
    original=Image.open(source).convert('RGB').resize((w,h),Image.Resampling.LANCZOS)
    merged=composite(layers)
    assert merged.tobytes()==Image.open(run/'composite.png').convert('RGBA').tobytes()
    aa=np.stack([np.asarray(x)[...,3]/255 for x in layers])
    rows={}
    # Measure actual response to a white versus black backdrop, in the saved RGB
    # composites. This is a source-over sensitivity test, not a refraction model.
    glass_white=np.asarray(composite(layers,{2},'#ffffff').convert('RGB'),dtype=float)
    glass_black=np.asarray(composite(layers,{2},'#000000').convert('RGB'),dtype=float)
    orig=np.asarray(original,dtype=float);full=np.asarray(merged.convert('RGB'),dtype=float)
    for name,box in REGIONS.items():
        x0,y0,x1,y1=[round(v*(w if i%2==0 else h)/1254) for i,v in enumerate(box)]
        masks=aa[:,y0:y1,x0:x1]
        rows[name]={'box_original':box,'mean_alpha_by_layer':masks.mean(axis=(1,2)).tolist(),
                    'glass_opaque_fraction':float((masks[2]>=254/255).mean()),
                    'glass_fractional_alpha_fraction':float(((masks[2]>0)&(masks[2]<254/255)).mean()),
                    'glass_alpha255_fraction':float((masks[2]==1).mean()),
                    'glass_black_white_rgb_mae':float(np.abs(glass_white[y0:y1,x0:x1]-glass_black[y0:y1,x0:x1]).mean()),
                    'recomposite_source_rgb_mae':float(np.abs(orig[y0:y1,x0:x1]-full[y0:y1,x0:x1]).mean())}
    out=run/'glass-review';out.mkdir(exist_ok=True)
    panels=[('Original',original),('All layers',merged)]
    panels.extend((name,composite(layers,{i},'#777777')) for i,name in enumerate(['Label','Cap','Glass and liquid','Shadow and reflection','Background']))
    panels.extend([('Label removed',composite(layers,{1,2,3,4})),('Bottle removed',composite(layers,{4})),('Glass on white',composite(layers,{2},'#ffffff')),('Glass on black',composite(layers,{2},'#111111')),('Glass on coral',composite(layers,{2},'#d88777'))])
    # Review board only, never published as a new source.
    tw=320;th=round(tw*h/w);board=Image.new('RGB',(4*tw,3*(th+24)),'#eeeeee');draw=ImageDraw.Draw(board)
    for i,(name,im) in enumerate(panels):
        x=i%4*tw;y=i//4*(th+24)
        draw.text((x+5,y+4),name,fill='#222222')
        board.paste(im.convert('RGB').resize((tw,th),Image.Resampling.LANCZOS),(x,y+24))
    board.save(out/'qa.jpg',quality=94)
    r=dict(scope='Raw native layers; preselected source ROIs, no ground truth alpha or physically correct refraction claim. White/black/coral are simple source-over composites.',regions=rows,size=[w,h],source_sha=meta['input_sha256'],
           source_mae=float(np.abs(np.asarray(original,dtype=float)-np.asarray(merged.convert('RGB'),dtype=float)).mean()),
           total_s=meta['total_s'],denoise_s=sum(meta['step_s']),peak_gib=meta['dit_peak_gib'])
    (out/'metrics.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()

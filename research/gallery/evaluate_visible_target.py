"""Compare original-preserving snow forest edits using native layer alpha."""
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research'))
from visible_target import visible_alpha,recolor,compare_masks
base=ROOT/'outputs/gallery-snow-village-5-bf16-512-s42'
parser=argparse.ArgumentParser()
parser.add_argument('--layers',type=int,choices=(1,2,5),default=1)
parser.add_argument('--steps',type=int,choices=(6,8,12),default=6)
args=parser.parse_args()
if args.layers==5:
    cand=ROOT/('outputs/speed-snow-village-euler-6-shift3-s42' if args.steps==6 else 'outputs/speed-snow-village-euler-8-s42' if args.steps==8 else 'outputs/gallery-snow-village-5-bf16-512-s42')
else:
    cand=ROOT/f'outputs/visible-snow-forest-{args.layers}-euler{args.steps}-s42'
b,c=[json.loads((p/'result.json').read_text()) for p in (base,cand)]
assert all(m['stage']=='generated_pending_visual_qa' for m in (b,c))
assert all(b[k]==c[k] for k in ('model','source_revision','input_sha256','resolution','seed','cfg','bucket'))
assert c['num_layers']==args.layers and b['num_layers']==5 and c['steps']==args.steps
source=ROOT/'inputs/gallery/snow-village.png'
assert hashlib.sha256(source.read_bytes()).hexdigest()==b['input_sha256']
def stack(p):
    return [np.asarray(Image.open(f).convert('RGBA')) for f in sorted(p.glob('layer-*.png'))]
layers=stack(base);candidate=stack(cand)
ref=visible_alpha(layers,2)
index=2 if args.layers==5 else 0
raw=candidate[index]
a=visible_alpha(candidate,index)
im=np.asarray(Image.open(source).convert('RGB').resize(raw.shape[:2][::-1],Image.Resampling.LANCZOS))
dest=cand/'visible-review';dest.mkdir(exist_ok=True)
Image.fromarray(im).save(dest/'source.png')
for name,mask in [('reference',ref),('candidate',a)]:
    Image.fromarray(np.rint(mask*255).astype(np.uint8)).save(dest/(name+'-mask.png'))
    Image.fromarray(recolor(im,mask)).save(dest/(name+'-edit.png'))
Image.fromarray(raw).save(dest/'candidate-rgba.png')
def timing(m):
    return dict(seconds=m['total_s'],denoise_s=sum(m['step_s']),peak_gib=m['dit_peak_gib'],
                layers=m['num_layers'],steps=m['steps'],tokens=1008*(m['num_layers']+2),
                condition_included='llm_s' in m,shift=m.get('optimization',{}).get('scheduler_shift') or 6)
r=dict(scope='Source RGB desaturated using visible alpha; not generated RGB. Reference mask derived from five-layer result, not ground truth. Prompt, layer count, steps or schedule may differ; timing is from separate runs.',
       baseline=timing(b),candidate=timing(c),
       masks=compare_masks(ref,a),edit_mae=float(np.abs(recolor(im,a).astype(float)-recolor(im,ref)).mean()),input_sha256=b['input_sha256'])
if args.layers==5:
    source_native=Image.open(source).convert('RGB')
    native=np.asarray(source_native)
    masks=[np.asarray(Image.open(dest/(name+'-mask.png')).resize(source_native.size,Image.Resampling.BILINEAR))/255 for name in ('reference','candidate')]
    x,y=(recolor(native,m) for m in masks)
    assert np.array_equal(y[masks[1]==0],native[masks[1]==0])
    for name,img in [('reference',x),('candidate',y)]:
        Image.fromarray(img).save(dest/('native-'+name+'-edit.png'),optimize=True)
    r['native_edit']=dict(size=list(source_native.size),mask_interpolation='bilinear; output alpha mask quantized to uint8 before resize',
        edit_mae=float(np.abs(x.astype(float)-y.astype(float)).mean()),unchanged_pixel_fraction=float(np.all(native==y,axis=-1).mean()),
        zero_mask_fraction=float((masks[1]==0).mean()),zero_mask_pixels_exact=True)
(dest/'metrics.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))

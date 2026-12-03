"""Package the original-preserving snow forest experiment and reference comparison."""
from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research'))
from visible_target import visible_alpha,recolor,compare_masks
base=ROOT/'outputs/gallery-snow-village-5-bf16-512-s42'
cand=ROOT/'outputs/visible-snow-forest-1-euler6-s42'
b,c=[json.loads((p/'result.json').read_text()) for p in (base,cand)]
assert all(m['stage']=='generated_pending_visual_qa' for m in (b,c))
assert all(b[k]==c[k] for k in ('model','source_revision','input_sha256','resolution','seed','cfg','bucket'))
assert c['num_layers']==1 and b['num_layers']==5
source=ROOT/'inputs/gallery/snow-village.png'
assert hashlib.sha256(source.read_bytes()).hexdigest()==b['input_sha256']
layers=[np.asarray(Image.open(p).convert('RGBA')) for p in sorted(base.glob('layer-*.png'))]
raw=np.asarray(Image.open(cand/'layer-01.png').convert('RGBA'))
ref=visible_alpha(layers,2)
a=raw[...,3]/255
im=np.asarray(Image.open(source).convert('RGB').resize(raw.shape[:2][::-1],Image.Resampling.LANCZOS))
dest=cand/'visible-review';dest.mkdir(exist_ok=True)
Image.fromarray(im).save(dest/'source.png')
for name,mask in [('reference',ref),('candidate',a)]:
    Image.fromarray(np.rint(mask*255).astype(np.uint8)).save(dest/(name+'-mask.png'))
    Image.fromarray(recolor(im,mask)).save(dest/(name+'-edit.png'))
r=dict(scope='Different prompt, layer count and steps. Source RGB desaturated using candidate alpha; not generated RGB. Reference mask derived from five-layer result, not ground truth.',
       baseline=dict(seconds=b['total_s'],denoise_s=sum(b['step_s']),peak_gib=b['dit_peak_gib'],layers=5,steps=b['steps'],tokens=7056),
       candidate=dict(seconds=c['total_s'],denoise_s=sum(c['step_s']),peak_gib=c['dit_peak_gib'],layers=1,steps=c['steps'],tokens=3024),
       masks=compare_masks(ref,a),edit_mae=float(np.abs(recolor(im,a).astype(float)-recolor(im,ref)).mean()),input_sha256=b['input_sha256'])
(dest/'metrics.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))

"""Oracle occlusion geometry from completed RGBA, not measured sparse inference."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ROOT=Path(__file__).resolve().parents[1]


def budget(layers, patch=16, halo=0):
    """Count patches whose entire footprint is hidden by at least one opaque upper pixel.
    Halo erodes the pixel mask, but is not a proof of VAE/attention independence.
    """
    h,w=layers[0].shape[:2]
    if h%patch or w%patch:
        raise ValueError("unaligned dimensions")
    hidden=np.zeros((h,w),bool)
    count=0
    for layer in layers:
        if layer.shape!=(h,w,4):
            raise ValueError("invalid layer")
        mask=hidden
        if halo:
            mask=np.asarray(Image.fromarray(hidden.astype(np.uint8)*255).filter(ImageFilter.MinFilter(2*halo+1)))==255
        count+=int(mask.reshape(h//patch,patch,w//patch,patch).all(axis=(1,3)).sum())
        hidden |= layer[...,3]==255
    per_frame=(h//patch)*(w//patch)
    return dict(patches=count,exported_tokens=per_frame*len(layers),image_tokens=per_frame*(len(layers)+2),
                exported_fraction=count/(per_frame*len(layers)),image_fraction=count/(per_frame*(len(layers)+2)))


def main():
    cfg=json.loads((ROOT/'research/config/transformer/config.json').read_text())
    vae=json.loads((ROOT/'research/config/vae/config.json').read_text())
    patch=cfg['all_patch_size'][0]*(2**(len(vae['dim_mult'])-1))
    assert patch==16
    cases=[]
    for c in json.loads((ROOT/'gallery/cases.json').read_text()):
        p=ROOT/'gallery/cases'/c['id']
        layers=[np.asarray(Image.open(x).convert('RGBA')) for x in sorted(p.glob('layer-*.png'))]
        cases.append(dict(id=c['id'],name=c['title'],layers=len(layers),size=list(layers[0].shape[:2][::-1]),
                          no_halo=budget(layers,patch),halo16=budget(layers,patch,16)))
    print(json.dumps(dict(scope='Oracle count from finished baseline RGBA. No sparse model execution, speed estimate, or VAE correctness guarantee. All image frames include exported layers, discarded frame0 and reference; text/padding excluded.',patch_pixels=patch,cases=cases),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

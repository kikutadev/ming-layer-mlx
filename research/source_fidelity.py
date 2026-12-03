"""Conservative source detail restoration on already generated Ming RGBA.
No alpha edits or invented hidden pixels. Original generation is retained.
An ownership/color guard reduces, but cannot guarantee elimination of,
semantic ghosts when the model's layer boundaries are wrong.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,distance_transform_edt,binary_closing,binary_fill_holes

def compose(layers):
    out=Image.new("RGBA",layers[0].size)
    for im in reversed(layers):out.alpha_composite(im)
    return out

def smooth_weight(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)

def restore(layers,source):
    if source.mode not in ("RGB","RGBA"):source=source.convert("RGBA")
    if source.mode=="RGBA" and np.asarray(source)[...,3].min()!=255:
        raise ValueError("this source transfer experiment requires an opaque original")
    src=np.asarray(source.convert("RGB"),dtype=np.float32)
    scaled=[im.convert("RGBa").resize(source.size,Image.Resampling.LANCZOS).convert("RGBA") for im in layers]
    trans=np.ones(src.shape[:2],np.float32)
    low_src=gaussian_filter(src,(2,2,0))
    # Compare the composite (not hidden layer pixels) at the same coordinates.
    pred=np.asarray(compose(scaled).convert("RGB"),dtype=np.float32)
    low_pred=gaussian_filter(pred,(2,2,0))
    mismatch=np.max(np.abs(low_src-low_pred),axis=-1)
    agreement=1-smooth_weight((mismatch-7)/13)
    result=[];records=[]
    for i,im in enumerate(scaled):
        arr=np.array(im);before=arr.copy();alpha=arr[...,3].astype(np.float32)/255
        visible=alpha*trans
        confident=(alpha>=.995)&(trans>=.995)
        if i==len(scaled)-1:
            # Reject small foreground holes even when their predicted alpha is zero.
            occluded=binary_fill_holes(binary_closing((1-trans)>.005,structure=np.ones((11,11),bool)))
            confident &= ~occluded
        distance=distance_transform_edt(confident)
        blend=smooth_weight((distance-7)/8)*agreement
        # Protect high-contrast geometry disagreements: only use source detail
        # when smoothed source and composite agree locally.
        target=src
        arr[...,:3]=np.rint(arr[...,:3]*(1-blend[...,None])+target*blend[...,None]).astype(np.uint8)
        changed=np.any(arr[...,:3]!=before[...,:3],axis=-1)
        assert np.array_equal(arr[...,3],before[...,3])
        assert not np.any(changed&~confident)
        assert not np.any(changed&(distance<=7))
        records.append(dict(layer=i+1,changed_fraction=float(changed.mean()),full_transfer_fraction=float((blend==1).mean()),hidden_or_boundary_changed=0))
        result.append(Image.fromarray(arr,"RGBA"))
        trans*=1-alpha
    return scaled,result,records

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True);p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    data=json.loads((a.input/"result.json").read_text())
    assert data["stage"]=="generated_pending_visual_qa"
    assert data["input_sha256"]==hashlib.sha256(a.source.read_bytes()).hexdigest()
    raw=[Image.open(f).convert("RGBA") for f in sorted(a.input.glob("layer-*.png"))]
    assert len(raw)==data["num_layers"]
    src=Image.open(a.source)
    base,candidate,records=restore(raw,src)
    a.out.mkdir(parents=True)
    for i,im in enumerate(candidate):im.save(a.out/f"layer-{i+1:02d}.png")
    c0,c1=compose(base),compose(candidate)
    c1.save(a.out/"composite.png")
    box=(320,0,930,630)
    ref=np.asarray(src.convert("RGB"),dtype=np.float32)
    def error(im):
        d=np.abs(np.asarray(im.convert("RGB"),dtype=np.float32)-ref)
        return dict(rgb_mae=float(d.mean()),face_rgb_mae=float(d[box[1]:box[3],box[0]:box[2]].mean()))
    r=dict(method="conservative source RGB transfer with per-layer alpha/transmittance, 7px erosion and local low-frequency agreement; not native inference",input=data["input_sha256"],native_size=list(raw[0].size),size=list(src.size),baseline=error(c0),candidate=error(c1),layers=records)
    (a.out/"result.json").write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2))
    # Inspect normal composition, isolated head, and displaced hair against
    # both light/dark backdrops; do not evaluate the original composite alone.
    fw,fh=box[2]-box[0],box[3]-box[1]
    board=Image.new("RGB",(3*fw,3*fh),"#555555")
    def shifted(layers):
        im=compose(layers[1:]);im.alpha_composite(layers[0],(35,-10));return im
    rows=[[src,c0,c1],[base[0],base[1],candidate[1]],[shifted(base),shifted(candidate),candidate[0]]]
    for y,row in enumerate(rows):
        for x,im in enumerate(row):
            crop=im.convert("RGBA").crop(box)
            bg=Image.new("RGBA",crop.size,"#555555");bg.alpha_composite(crop);board.paste(bg.convert("RGB"),(x*fw,y*fh))
    board.save(a.out/"qa.jpg",quality=95)
if __name__=="__main__":main()

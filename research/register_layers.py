"""Experimental common-coordinate alignment of generated RGBA to original art.
Use reversible-confidence optical flow, then apply exactly the same smooth
coordinate transform to every layer in premultiplied space. No new segmentation
or inpainting. Hidden pixels may move with the shared transform.
"""
import argparse,json,hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from source_fidelity import compose,restore,smooth_weight

def align(layers,source):
    w,h=source.size
    scaled=[im.convert("RGBa").resize((w,h),Image.Resampling.LANCZOS).convert("RGBA") for im in layers]
    original=np.asarray(source.convert('RGB'))
    predicted=np.asarray(compose(scaled).convert('RGB'))
    # DIS works on luminance. Compare at common resolution, before source transfer.
    ref=cv2.cvtColor(original,cv2.COLOR_RGB2GRAY)
    gen=cv2.cvtColor(predicted,cv2.COLOR_RGB2GRAY)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward=dis.calc(ref,gen,None)
    reverse=dis.calc(gen,ref,None)
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    def remap(a,flow,interp=cv2.INTER_LINEAR):
        return cv2.remap(a,xx+flow[...,0],yy+flow[...,1],interp,borderMode=cv2.BORDER_REPLICATE)
    fb=np.linalg.norm(forward+remap(reverse,forward),axis=-1)
    length=np.linalg.norm(forward,axis=-1)
    # Reject large motions, ambiguous matching and border extrapolation.
    residual=np.abs(ref.astype(np.float32)-remap(gen,forward).astype(np.float32))
    old=np.abs(ref.astype(np.float32)-gen.astype(np.float32))
    local_gain=cv2.GaussianBlur(old-residual,(0,0),3)
    confidence=(1-smooth_weight((fb-0.75)/2.25))*(1-smooth_weight((length-6)/10))*smooth_weight(local_gain/4)
    confidence*=smooth_weight(np.minimum.reduce([xx,yy,w-1-xx,h-1-yy])/16)
    confidence=cv2.GaussianBlur(confidence,(0,0),3)
    flow=cv2.GaussianBlur(forward*confidence[...,None],(0,0),2)
    # No discontinuous per-layer warps: each layer uses the same map.
    det=(1+np.gradient(flow[...,0],axis=1))*(1+np.gradient(flow[...,1],axis=0))-np.gradient(flow[...,0],axis=0)*np.gradient(flow[...,1],axis=1)
    # If local foldover is possible, shrink the entire field.
    for _ in range(8):
        if det.min()>.25:break
        flow*=.5
        det=(1+np.gradient(flow[...,0],axis=1))*(1+np.gradient(flow[...,1],axis=0))-np.gradient(flow[...,0],axis=0)*np.gradient(flow[...,1],axis=1)
    assert det.min()>.25
    aligned=[]
    for im in scaled:
        # Float premultiplication avoids 8-bit double rounding at thin boundaries.
        a=np.asarray(im,dtype=np.float32)/255
        prem=np.concatenate([a[...,:3]*a[...,3:4],a[...,3:4]],axis=-1)
        b=remap(prem,flow)
        alpha=b[...,3:4]
        rgb=np.divide(b[...,:3],alpha,out=np.zeros_like(b[...,:3]),where=alpha>1e-7)
        aligned.append(Image.fromarray(np.rint(np.clip(np.concatenate([rgb,alpha],axis=-1),0,1)*255).astype(np.uint8),'RGBA'))
    return scaled,aligned,dict(flow_mean_px=float(np.linalg.norm(flow,axis=-1).mean()),flow_max_px=float(np.linalg.norm(flow,axis=-1).max()),min_jacobian=float(det.min()),nonzero_fraction=float((np.linalg.norm(flow,axis=-1)>.25).mean()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    r=json.loads((a.input/'result.json').read_text())
    assert r['stage']=='generated_pending_visual_qa' and r['input_sha256']==hashlib.sha256(a.source.read_bytes()).hexdigest()
    raw=[Image.open(f).convert('RGBA') for f in sorted(a.input.glob('layer-*.png'))];assert len(raw)==r['num_layers']
    src=Image.open(a.source)
    base,aligned,stats=align(raw,src)
    _,candidate,transfer=restore(aligned,src)
    _,unregistered,_=restore(raw,src)
    a.out.mkdir(parents=True)
    for i,im in enumerate(candidate):im.save(a.out/f'layer-{i+1:02d}.png')
    comp=compose(candidate);comp.save(a.out/'composite.png')
    box=(320,0,930,630)
    ref=np.asarray(src.convert('RGB'),dtype=np.float32)
    def error(ims):
        d=np.abs(np.asarray(compose(ims).convert('RGB'),dtype=np.float32)-ref)
        return dict(rgb_mae=float(d.mean()),face_rgb_mae=float(d[box[1]:box[3],box[0]:box[2]].mean()))
    report=dict(method='confidence-gated common optical-flow registration in premultiplied RGBA followed by guarded source transfer; postprocess, not native inference',source_sha256=r['input_sha256'],native_size=list(raw[0].size),size=list(src.size),flow=stats,baseline=error(base),aligned=error(aligned),source_only=error(unregistered),candidate=error(candidate),transfer=transfer,limitations='Alpha and hidden pixels are spatially remapped by common field. No true layer ground truth.')
    (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    fw,fh=box[2]-box[0],box[3]-box[1]
    board=Image.new('RGB',(3*fw,3*fh),'#555555')
    def shifted(ims):
        c=compose(ims[1:]);c.alpha_composite(ims[0],(35,-10));return c
    for j,row in enumerate([[src,compose(unregistered),comp],[unregistered[0],unregistered[1],candidate[1]],[shifted(unregistered),shifted(candidate),candidate[0]]]):
        for i,im in enumerate(row):
            crop=im.convert('RGBA').crop(box);bg=Image.new('RGBA',crop.size,'#555555');bg.alpha_composite(crop);board.paste(bg.convert('RGB'),(i*fw,j*fh))
    board.save(a.out/'qa.jpg',quality=95)
if __name__=='__main__':main()

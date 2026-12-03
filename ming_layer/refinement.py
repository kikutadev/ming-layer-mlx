"""Experimental native-resolution latent refinement using an existing decomposition.

The clean low-resolution layer latents are resized in latent space and noised
at the chosen FlowMatch sigma. The high-resolution DiT sees the original
reference latent, not a resized composite image. This is a warm start rather
than a from-noise full-resolution run.
"""
import hashlib,json
from pathlib import Path
import numpy as np
import mlx.core as mx
from PIL import Image

def resize_latents(z,h,w):
    if z.ndim!=5 or z.shape[0]!=1:raise ValueError("expected [1,C,F,H,W]")
    a=np.asarray(z.astype(mx.float32))
    if a.shape[-2:]==(h,w):return mx.array(a)
    out=np.empty((*a.shape[:-2],h,w),np.float32)
    for index in np.ndindex(a.shape[:-2]):
        out[index]=np.asarray(Image.fromarray(a[index]).resize((w,h),Image.Resampling.BICUBIC),dtype=np.float32)
    return mx.array(out)

def prepare_refinement(directory,reference,report):
    directory=Path(directory)
    previous=json.loads((directory/'result.json').read_text())
    if previous.get('stage')!='generated_pending_visual_qa':raise ValueError("refinement source must be a completed generation")
    for k in ('input_sha256','prompt','num_layers','model','source_revision'):
        if previous.get(k)!=report.get(k):raise ValueError(f"refinement source mismatch: {k}")
    if previous['resolution']>=report['resolution']:raise ValueError("refinement source must be lower resolution")
    path=directory/'latents.safetensors'
    data=mx.load(str(path))
    z=data['latents'];b,c,h,w=reference.shape
    if z.ndim!=5 or z.shape[:3]!=(b,c,report['num_layers']):raise ValueError("source latent shape mismatch")
    z=resize_latents(z,h,w)
    if 'frame0' in data:
        frame0=resize_latents(data['frame0'],h,w)
        frame0_method='source_frame0'
    else:
        frame0=reference.astype(mx.float32)[:,:,None]
        frame0_method='reference_latent_substitute'
    clean=mx.concatenate([frame0,z],axis=2);mx.eval(clean)
    if not bool(mx.all(mx.isfinite(clean)).item()):raise ValueError("non-finite refinement input")
    provenance=dict(source=directory.name,source_resolution=previous['resolution'],source_bucket=previous['bucket'],latent_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frame0=frame0_method,method='bicubic latent resize + FlowMatch noise + native-resolution denoising')
    return clean,provenance

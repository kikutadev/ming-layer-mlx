"""Layer denoising using precomputed image and text conditions (native MLX)."""
import mlx.core as mx
import numpy as np
from .torch_rng import randn
from .scheduler import FlowMatchEuler

def sample(dit, scheduler_config, reference, cond, cond2, *, num_layers, steps=12, seed=42, cfg=2.0, callback=None, cache_context=True):
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("num_layers must be a positive integer")
    if reference.ndim != 4 or reference.shape[0] != 1:
        raise ValueError("reference must be [1,C,H,W]")
    _, c, h, w = reference.shape
    frames = num_layers + 1  # upstream frame 0 is not exported
    noise = randn((frames,c,h,w), seed)
    latents = mx.array(noise.transpose(1,0,2,3)[None])
    ts, sigmas = FlowMatchEuler(scheduler_config).schedule(steps,(h//2)*(w//2))
    # Upstream zeroes raw condition tensors, before projecting them.
    pos = dit.encode_condition(cond) if cond is not None else None
    neg = dit.encode_condition(mx.zeros_like(cond)) if cond is not None else None
    neg2 = mx.zeros_like(cond2) if cond2 is not None else None
    key = f"{dit.patch}-{dit.fpatch}"
    dtype = dit.all_x_embedder[key].weight.dtype
    ref = reference.astype(dtype)
    if cache_context:
        ctx_pos = dit.prepare_context(pos, cond2, h, w, frames+1)
        ctx_neg = dit.prepare_context(neg, neg2, h, w, frames+1) if cfg > 1 else None
    else:
        ctx_pos = ctx_neg = None
    for i,t in enumerate(ts):
        tt = mx.array([(1000-float(t))/1000],dtype=mx.float32)
        noisy = latents.astype(dtype)
        positive = dit(noisy,tt,pos,cond2,ref,prepared_context=ctx_pos)
        mx.eval(positive)
        if cfg > 1:
            negative = dit(noisy,tt,neg,neg2,ref,prepared_context=ctx_neg)
            velocity = positive + cfg*(positive-negative)
        else:
            velocity = positive
        latents = latents - float(sigmas[i+1]-sigmas[i])*velocity
        mx.eval(latents)
        if callback is not None:
            callback(i+1,latents)
    return latents[:,:,1:]

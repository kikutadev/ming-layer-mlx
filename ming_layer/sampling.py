"""Layer denoising using precomputed image and text conditions (native MLX)."""
import mlx.core as mx
import numpy as np
import math
from .torch_rng import randn
from .scheduler import FlowMatchEuler

def ab2_velocity(velocity, previous_velocity, step_size, previous_step_size, *, max_ratio=2.0):
    """Variable-step Adams-Bashforth 2 for the increasing-time flow ODE.
    Extrapolate a linear velocity history over the current interval. A large
    step-ratio amplifies model error; fall back to Euler rather than extrapolate.
    The sign convention matches the native Ming update z += (sigma_i-sigma_next)*v.
    """
    if step_size <= 0:
        raise ValueError("AB2 requires a positive step size")
    if previous_velocity is None or previous_step_size is None or previous_step_size <= 0:
        return velocity, False
    ratio=step_size/previous_step_size
    if not math.isfinite(ratio) or ratio>max_ratio:
        return velocity, False
    return velocity+(.5*ratio)*(velocity-previous_velocity), True

def guidance_forecast(last, older, sigma, last_sigma, older_sigma, threshold):
    """Predict CFG delta from two actual refreshes, not from prior predictions.

    Reject extrapolation if its correction exceeds the per-frame relative
    L1 bound or its interval is too large. This is a stability heuristic,
    not a bound on the unknown true guidance error.
    """
    if older is None or last is None or not older_sigma>last_sigma>sigma:
        return None,None
    ratio=(last_sigma-sigma)/(older_sigma-last_sigma)
    if not math.isfinite(ratio) or ratio>1.5:
        return None,None
    correction=(last-older)*ratio
    score=float(mx.max(mx.mean(mx.abs(correction),axis=(1,3,4))/
                        mx.maximum(mx.mean(mx.abs(last),axis=(1,3,4)),1e-8)).item())
    if not math.isfinite(score) or score>threshold:
        return None,score if math.isfinite(score) else None
    return last+correction,score


def sample(dit, scheduler_config, reference, cond, cond2, *, num_layers, steps=12, seed=42, cfg=2.0, callback=None, cache_context=True, cfg_batch=False, cache_image=True, skip_zero=True, cfg_reuse=1, stats=None, block_cache_threshold=0., block_cache_max_hits=1, initial_clean=None, start_step=0, return_full=False, resume_latents=None,block_cache_frame_guard=False, solver="euler", grouped_cache_threshold=0., grouped_cache_size=6, cfg_extrapolate_threshold=0.,token_reuse_fraction=0.,token_reuse_threshold=.25,token_cache_gib=8.,token_max_age=1):
    if not math.isfinite(token_reuse_fraction) or not 0<=token_reuse_fraction<1:
        raise ValueError("invalid token reuse fraction")
    if token_reuse_fraction and (not math.isfinite(token_cache_gib) or token_cache_gib<=0):
        raise ValueError("invalid token cache budget")
    if token_reuse_fraction and (not cache_context or not cache_image or cfg_batch or cfg<=1 or cfg_reuse!=1
            or grouped_cache_threshold or block_cache_threshold or resume_latents is not None or initial_clean is not None
            or start_step or solver!="euler" or not skip_zero or dit.trim_last_block):
        raise ValueError("token reuse requires fresh full-CFG Euler and no other cache")
    if not math.isfinite(cfg_extrapolate_threshold) or cfg_extrapolate_threshold<0:
        raise ValueError("CFG extrapolation threshold must be finite and >= 0")
    if cfg_extrapolate_threshold and (cfg_reuse<=1 or block_cache_threshold or grouped_cache_threshold or solver!="euler" or resume_latents is not None or initial_clean is not None):
        raise ValueError("CFG extrapolation requires cfg_reuse > 1 and no other cache or warm start")
    if not math.isfinite(grouped_cache_threshold) or grouped_cache_threshold<0:
        raise ValueError("grouped cache threshold must be finite and >= 0")
    if grouped_cache_threshold and (not cache_context or not cache_image or cfg_batch or cfg<=1 or cfg_reuse!=1
            or block_cache_threshold or resume_latents is not None or initial_clean is not None or start_step
            or solver!="euler" or not skip_zero or getattr(dit,"_stream_joint",None) is None or dit.trim_last_block):
        raise ValueError("grouped cache requires fresh streamed full-CFG Euler, full sequence and no other cache")
    if solver not in ("euler","ab2"):
        raise ValueError("unknown solver")
    if solver=="ab2" and (resume_latents is not None or initial_clean is not None or start_step or cfg_reuse!=1 or block_cache_threshold>0 or not skip_zero):
        raise ValueError("experimental AB2 requires fresh sampling, full CFG, no residual cache, and zero-step elision")
    if not math.isfinite(block_cache_threshold) or block_cache_threshold<0:raise ValueError("block_cache_threshold must be >= 0")
    if block_cache_frame_guard and block_cache_threshold<=0:raise ValueError("frame guard requires block cache")
    if block_cache_threshold>0 and not cache_image:raise ValueError("block cache requires shared image refiner")
    if cfg_reuse<1:raise ValueError("cfg_reuse must be >= 1")
    if cfg_reuse>1 and cfg<=1:raise ValueError("cfg_reuse requires CFG")
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("num_layers must be a positive integer")
    if reference.ndim != 4 or reference.shape[0] != 1:
        raise ValueError("reference must be [1,C,H,W]")
    _, c, h, w = reference.shape
    frames = num_layers + 1  # upstream frame 0 is not exported
    noise = randn((frames,c,h,w), seed)
    latents = mx.array(noise.transpose(1,0,2,3)[None])
    ts, sigmas = FlowMatchEuler(scheduler_config).schedule(steps,(h//2)*(w//2))
    if not 0<=start_step<=len(ts):raise ValueError("start_step out of schedule")
    if resume_latents is not None:
        if initial_clean is not None or cfg_reuse!=1 or block_cache_threshold>0:
            raise ValueError("resume requires stateless sampling without refinement")
        if resume_latents.shape!=latents.shape or resume_latents.dtype!=mx.float32:
            raise ValueError("invalid resume latent shape or dtype")
        if not bool(mx.all(mx.isfinite(resume_latents)).item()):
            raise ValueError("non-finite resume latents")
        latents=resume_latents
    elif initial_clean is None and start_step!=0:
        raise ValueError("nonzero start requires clean or checkpoint latents")
    if start_step==len(ts):
        if resume_latents is None:raise ValueError("terminal start requires checkpoint")
        if stats is not None:stats.update(model_steps=[],cfg_refresh=[],skipped_zero=[],start_step=start_step+1,start_sigma=float(sigmas[-1]))
        return latents if return_full else latents[:,:,1:]
    if initial_clean is not None:
        if initial_clean.shape!=latents.shape:raise ValueError("initial latent shape mismatch")
        sigma=float(sigmas[start_step])
        if sigma<=0:raise ValueError("refinement must start before terminal zero sigma")
        latents=(1.-sigma)*initial_clean.astype(mx.float32)+sigma*latents
        mx.eval(latents)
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
    if cfg_batch and cfg > 1:
        pair = lambda a,b: mx.concatenate([a,b],axis=0) if a is not None else None
        bp,bp2,br=pair(pos,neg),pair(cond2,neg2),pair(ref,ref)
        bc=pair(ctx_pos,ctx_neg)
        mx.eval(*[v for v in (bp,bp2,br,bc) if v is not None])
    cap_len=(0 if pos is None else pos.shape[1])+(0 if cond2 is None else cond2.shape[1])
    active=[i for i in range(start_step,len(ts)) if sigmas[i+1]!=sigmas[i]]
    last_active=active[-1] if active else -1
    previous_delta=None;refresh_index=-1
    older_delta=None;older_sigma=None;last_sigma=None
    previous_velocity=None;previous_step_size=None
    caches={}
    if block_cache_threshold>0:
        from .residual_cache import BlockResidualCache
        caches={name:BlockResidualCache(block_cache_threshold,block_cache_max_hits,frame_guard=block_cache_frame_guard) for name in ("positive","negative","batch")}
    grouped=None
    if grouped_cache_threshold:
        from .residual_cache import GroupedResidualCache
        grouped=[GroupedResidualCache(grouped_cache_threshold,grouped_cache_size,dit._stream_joint_count) for _ in range(2)]
        if stats is not None:
            stats["grouped_cache"]={name:dict(groups=c.log,calls=c.calls) for name,c in zip(("positive","negative"),grouped)}
    token_caches=None
    if token_reuse_fraction:
        from .token_cache import TokenResidualCache
        token_caches=[TokenResidualCache(token_reuse_fraction,token_reuse_threshold,int(token_cache_gib*2**30/2),getattr(dit,"_stream_joint_count",len(dit.layers)),max_age=token_max_age) for _ in range(2)]
        if stats is not None:stats["token_cache"]={name:c.log for name,c in zip(("positive","negative"),token_caches)}
    def cache_args(name,i):
        if not caches:return {}
        return dict(residual_cache=caches[name],cache_force=i<start_step+2 or i>=last_active-1,cache_step=i+1)
    if stats is not None:
        stats.update(model_steps=[],cfg_refresh=[],skipped_zero=[],start_step=start_step+1,start_sigma=float(sigmas[start_step]))
        stats["solver"]=solver
        if cfg_extrapolate_threshold:stats["cfg_forecast"]=[]
        if solver=="ab2":stats["ab2_steps"]=[];stats["ab2_euler_steps"]=[]
        if caches:stats["block_cache"]={k:v.log for k,v in caches.items()}
        if getattr(dit,"_stream_joint",None) is not None:stats["streamed_cfg_pair"]=[]
    for i in range(start_step,len(ts)):
        t=ts[i]
        if skip_zero and sigmas[i+1]==sigmas[i]:
            if stats is not None:stats["skipped_zero"].append(i+1)
            if callback is not None:callback(i+1,latents)
            continue
        # Refresh initial steps and the last two effective steps. A frozen
        # guidance residual is approximate and opt-in; never reuse noise
        # prediction itself. All positive branches still run.
        refresh=cfg>1 and (cfg_reuse==1 or previous_delta is None or i<start_step+2 or i>=last_active-1 or i-refresh_index>=cfg_reuse)
        forecast=None
        if cfg_extrapolate_threshold and not refresh:
            forecast,score=guidance_forecast(previous_delta,older_delta,float(sigmas[i]),last_sigma,older_sigma,cfg_extrapolate_threshold)
            refresh=forecast is None
            if stats is not None:
                stats["cfg_forecast"].append(dict(step=i+1,accepted=not refresh,score=score))
        if cfg_extrapolate_threshold and refresh:
            older_delta,older_sigma=previous_delta,last_sigma
            last_sigma=float(sigmas[i])
        if stats is not None:
            stats["model_steps"].append(i+1)
            if refresh:stats["cfg_refresh"].append(i+1)
        tt = mx.array([(1000-float(t))/1000],dtype=mx.float32)
        noisy = latents.astype(dtype)
        prepared = dit.prepare_image(noisy,tt,cap_len,ref) if cache_image else None
        if (refresh and not cfg_batch and prepared is not None and
            ctx_pos is not None and ctx_neg is not None and (token_caches is not None or getattr(dit,"_stream_joint",None) is not None)):
            positive,negative=dit.denoise_pair(prepared,ctx_pos,ctx_neg,
                residual_caches=(caches["positive"],caches["negative"]) if caches else None,
                cache_force=i<start_step+2 or i>=last_active-1,cache_step=i+1,grouped_caches=grouped,token_caches=token_caches,
                token_store=(i+1>=start_step+2 and i+1<last_active-1))
            previous_delta=positive-negative;refresh_index=i
            velocity=positive+cfg*previous_delta
            if stats is not None and "streamed_cfg_pair" in stats:stats["streamed_cfg_pair"].append(i+1)
        elif cfg_batch and refresh:
            if prepared is not None:
                out = dit.denoise_prepared(dit.repeat_prepared_image(prepared),bp,bp2,prepared_context=bc,**cache_args("batch",i))
            else:
                out = dit(pair(noisy,noisy),pair(tt,tt),bp,bp2,br,prepared_context=bc)
            positive,negative = out[:1],out[1:]
            previous_delta=positive-negative;refresh_index=i
            velocity = positive + cfg*previous_delta
        else:
            positive = dit.denoise_prepared(prepared,pos,cond2,prepared_context=ctx_pos,**cache_args("positive",i)) if prepared is not None else dit(noisy,tt,pos,cond2,ref,prepared_context=ctx_pos)
            mx.eval(positive)
            if refresh:
                negative = dit.denoise_prepared(prepared,neg,neg2,prepared_context=ctx_neg,**cache_args("negative",i)) if prepared is not None else dit(noisy,tt,neg,neg2,ref,prepared_context=ctx_neg)
                previous_delta=positive-negative;refresh_index=i
            velocity = positive + cfg*(forecast if forecast is not None else previous_delta) if cfg>1 else positive
        if solver=="ab2":
            step_size=float(sigmas[i]-sigmas[i+1])
            effective,used=ab2_velocity(velocity,previous_velocity,step_size,previous_step_size)
            if stats is not None:
                stats["ab2_steps" if used else "ab2_euler_steps"].append(i+1)
            latents=latents+step_size*effective
            mx.eval(velocity)
            previous_velocity=velocity;previous_step_size=step_size
        else:
            latents = latents - float(sigmas[i+1]-sigmas[i])*velocity
        mx.eval(latents)
        if not bool(mx.all(mx.isfinite(latents)).item()):raise RuntimeError(f"non-finite latents at step {i+1}")
        if callback is not None:
            callback(i+1,latents)
    return latents if return_full else latents[:,:,1:]

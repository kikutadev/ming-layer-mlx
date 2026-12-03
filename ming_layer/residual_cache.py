"""Experimental first-block residual cache for adjacent diffusion steps.

One cache per CFG branch or fixed batch. The first joint block always runs.
If its residual is sufficiently stable, approximate the remaining blocks
using the residual from the last full evaluation. This is not mathematically
equivalent, and is disabled by default.
"""
import math
import mlx.core as mx

class BlockResidualCache:
    def __init__(self,threshold,max_hits=1):
        if not math.isfinite(threshold) or threshold<=0:raise ValueError("threshold must be finite and positive")
        if max_hits<1:raise ValueError("max_hits must be positive")
        self.threshold=threshold;self.max_hits=max_hits
        self.first=None;self.rest=None;self.hits=0;self.log=[]

    def probe(self,before,after,n_out,*,force=False,step=None):
        first=after.astype(mx.float32)-before.astype(mx.float32)
        mx.eval(first)
        score=None
        if self.first is not None and self.first.shape==first.shape:
            score=float((mx.mean(mx.abs(first-self.first))/mx.maximum(mx.mean(mx.abs(self.first)),1e-8)).item())
        hit=not force and score is not None and math.isfinite(score) and score<=self.threshold and self.hits<self.max_hits
        self.log.append(dict(step=step,score=score if score is None or math.isfinite(score) else None,hit=hit,forced=force))
        if hit:
            self.hits+=1
            result=(after[:,:n_out].astype(mx.float32)+self.rest).astype(after.dtype)
            mx.eval(result)
            return result,first
        return None,first

    def update(self,first,after_first,final,n_out):
        self.first=first
        self.rest=final[:,:n_out].astype(mx.float32)-after_first[:,:n_out].astype(mx.float32)
        mx.eval(self.first,self.rest)
        self.hits=0

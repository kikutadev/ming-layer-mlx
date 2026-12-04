"""Experimental temporal residual reuse with true selected-query execution.

All current K/V are computed. Only refreshed rows execute Q, attention output
projection and FFN. No changes to original weights or output resolution.
"""
import math
import time
from typing import NamedTuple
import numpy as np
import mlx.core as mx

def signature(x,n):
    # 32 groups of channels; signed mean and mean magnitude. Not an error bound.
    d=x.shape[-1];groups=math.gcd(d,32)
    z=x[:,:n].astype(mx.float32).reshape(1,n,groups,d//groups)
    return mx.concatenate([mx.mean(z,axis=-1),mx.mean(mx.abs(z),axis=-1)],axis=-1)


def select_reuse(scores,frame_tokens,fraction,threshold):
    """At most fraction per frame; no reference/caption rows are candidates."""
    if len(scores)%frame_tokens:raise ValueError('invalid frame partition')
    limit=int(frame_tokens*fraction)
    out=[]
    for start in range(0,len(scores),frame_tokens):
        v=scores[start:start+frame_tokens]
        idx=np.argsort(v,kind='stable')[:limit]
        idx=idx[np.isfinite(v[idx]) & (v[idx]<=threshold)]
        out.extend((idx+start).tolist())
    return np.asarray(sorted(out),dtype=np.int32)


class TokenState(NamedTuple):
    signature: mx.array
    residual: mx.array
    age: np.ndarray


class TokenResidualCache:
    """Refresh each row independently; bound the age of every residual."""
    def __init__(self,fraction,threshold,budget_bytes,block_count,max_age=1):
        if not 0<fraction<1 or not math.isfinite(threshold) or threshold<=0 or budget_bytes<=0 or type(max_age) is not int or not 1<=max_age<=127:
            raise ValueError('invalid token cache configuration')
        self.fraction=fraction;self.threshold=threshold;self.budget_bytes=budget_bytes
        self.block_count=block_count;self.max_age=max_age
        self.entries={};self.log=[];self.eligible=None

    def configure(self,x,n):
        # Per branch: model-dtype residual, FP32 signature, uint8 age.
        bytes_per=n*(x.shape[-1]*x.itemsize+2*math.gcd(x.shape[-1],32)*4+1)
        count=min(self.block_count,self.budget_bytes//bytes_per)
        self.eligible=set(np.linspace(0,self.block_count-1,count,dtype=int).tolist()) if count else set()

    def run(self,i,block,x,mask,cos,sin,ad,n,frame_tokens,force,step,*,store=True):
        if self.eligible is None:self.configure(x,n)
        t=time.perf_counter()
        eligible=i in self.eligible
        old=self.entries.pop(i,None)
        store=store and eligible
        sig=signature(x,n) if store or (eligible and old is not None and not force) else None
        reused=np.empty(0,dtype=np.int32)
        diagnostics={}
        if eligible and old is not None and not force:
            score=mx.mean(mx.abs(sig-old.signature),axis=-1)/mx.maximum(mx.mean(mx.abs(old.signature),axis=-1),1e-6)
            scores=np.asarray(score[0])
            reused=select_reuse(np.where(old.age<self.max_age,scores,np.inf),frame_tokens,self.fraction,self.threshold)
            diagnostics.update(score_median=float(np.median(scores)),age_limited=int(np.sum(old.age>=self.max_age)))
        if len(reused):
            active=np.setdiff1d(np.arange(x.shape[1],dtype=np.int32),reused,assume_unique=True)
            y=block(x,mask,cos,sin,ad,query_rows=mx.array(active))
            r=mx.array(reused)
            cached=(x[:,r].astype(mx.float32)+old.residual[:,r].astype(mx.float32)).astype(x.dtype)
            order=mx.array(np.argsort(np.concatenate([active,reused])).astype(np.int32))
            y=mx.concatenate([y,cached],axis=1)[:,order]
        else:
            y=block(x,mask,cos,sin,ad)
        age=np.zeros(n,dtype=np.uint8) if store else None
        if store:
            residual=(y[:,:n].astype(mx.float32)-x[:,:n].astype(mx.float32)).astype(x.dtype)
            if len(reused):
                chosen=np.zeros(n,dtype=bool);chosen[reused]=True
                choose=mx.array(chosen)[None,:,None]
                # Preserve the actual last-refresh input and residual; never
                # promote a reconstructed row to a freshly computed one.
                residual=mx.where(choose,old.residual,residual)
                sig=mx.where(choose,old.signature,sig)
                age[reused]=old.age[reused]+1
            mx.eval(y,residual,sig)
            self.entries[i]=TokenState(sig,residual,age)
        else:
            mx.eval(y)
        self.log.append(dict(step=step,block=i,total=x.shape[1],reused=len(reused),
                             eligible=eligible,forced=force,stored=store,
                             max_reused_age=int(old.age[reused].max())+1 if len(reused) else 0,
                             seconds=time.perf_counter()-t,**diagnostics))
        return y

"""Experimental temporal residual reuse with true selected-query execution.

All current K/V are computed. Only refreshed rows execute Q, attention output
projection and FFN. No changes to original weights or output resolution.
"""
import math
import time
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


class TokenResidualCache:
    def __init__(self,fraction,threshold,budget_bytes,block_count):
        if not 0<fraction<1 or not math.isfinite(threshold) or threshold<=0 or budget_bytes<=0:
            raise ValueError('invalid token cache configuration')
        self.fraction=fraction;self.threshold=threshold;self.budget_bytes=budget_bytes
        self.block_count=block_count;self.entries={};self.log=[];self.eligible=None

    def configure(self,x,n):
        # Each branch has its own budget. Residuals in model dtype, signature FP32.
        bytes_per=n*(x.shape[-1]*(2 if x.dtype==mx.bfloat16 or x.dtype==mx.float16 else 4)+2*math.gcd(x.shape[-1],32)*4)
        count=min(self.block_count,self.budget_bytes//bytes_per)
        self.eligible=set(np.linspace(0,self.block_count-1,count,dtype=int).tolist()) if count else set()

    def run(self,i,block,x,mask,cos,sin,ad,n,frame_tokens,force,step,*,store=True,diagnose=False):
        if self.eligible is None:self.configure(x,n)
        if i not in self.eligible:
            y=block(x,mask,cos,sin,ad);mx.eval(y)
            self.log.append(dict(step=step,block=i,total=x.shape[1],reused=0,eligible=False))
            return y
        t=time.perf_counter()
        old=self.entries.pop(i,None)
        if force and not store and not diagnose:
            y=block(x,mask,cos,sin,ad);mx.eval(y)
            self.log.append(dict(step=step,block=i,total=x.shape[1],reused=0,eligible=True,forced=True,
                                 stored=False,seconds=time.perf_counter()-t))
            return y
        sig=signature(x,n);mx.eval(sig)
        reused=np.empty(0,dtype=np.int32);candidate=reused;diagnostics={}
        if old is not None and (not force or diagnose):
            prev,res=old
            score=mx.mean(mx.abs(sig-prev),axis=-1)/mx.maximum(mx.mean(mx.abs(prev),axis=-1),1e-6)
            scores=np.asarray(score[0])
            candidate=select_reuse(scores,frame_tokens,self.fraction,self.threshold)
            diagnostics.update(score_median=float(np.median(scores)),score_p90=float(np.quantile(scores,.9)),
                               candidate_rows=len(candidate))
            if not force:reused=candidate
        if len(reused):
            active=np.setdiff1d(np.arange(x.shape[1],dtype=np.int32),reused,assume_unique=True)
            y=block(x,mask,cos,sin,ad,query_rows=mx.array(active))
            r=mx.array(reused)
            cached=(x[:,r].astype(mx.float32)+res[:,r].astype(mx.float32)).astype(x.dtype)
            order=mx.array(np.argsort(np.concatenate([active,reused])).astype(np.int32))
            y=mx.concatenate([y,cached],axis=1)[:,order]
            mx.eval(y)
            # No consecutive reuse: next step for this block must refresh.
        else:
            y=block(x,mask,cos,sin,ad);mx.eval(y)
            if store or (diagnose and force and len(candidate)):
                residual=(y[:,:n].astype(mx.float32)-x[:,:n].astype(mx.float32)).astype(x.dtype)
                mx.eval(residual)
                if store:self.entries[i]=(sig,residual)
            if diagnose and force and len(candidate):
                # Full refresh gives a genuine counterfactual on the selected
                # rows; record how far the cached residual would have drifted.
                r=mx.array(candidate)
                actual=residual[:,r].astype(mx.float32)
                prior=res[:,r].astype(mx.float32)
                diff=actual-prior
                rms=mx.sqrt(mx.mean(diff*diff))
                diagnostics["oracle_residual_relative_rmse"]=float((rms/mx.maximum(mx.sqrt(mx.mean(actual*actual)),1e-8)).item())
                full=y[:,r].astype(mx.float32)
                predicted=(x[:,r].astype(mx.float32)+prior).astype(x.dtype).astype(mx.float32)
                diagnostics["oracle_output_relative_rmse"]=float((mx.sqrt(mx.mean((full-predicted)**2))/mx.maximum(mx.sqrt(mx.mean(full*full)),1e-8)).item())
        self.log.append(dict(step=step,block=i,total=x.shape[1],reused=len(reused),
                             eligible=True,forced=force,stored=i in self.entries,seconds=time.perf_counter()-t,**diagnostics))
        return y

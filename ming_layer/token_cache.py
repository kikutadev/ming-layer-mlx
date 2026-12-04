"""Experimental temporal residual reuse with true selected-query execution.

All current K/V are computed. Only refreshed rows execute Q, attention output
projection and FFN. No changes to original weights or output resolution.
"""
import math
import time
import numpy as np
import mlx.core as mx
from .dit import apply_rope, FUSED
from . import kernels


def selected_block(block,x,mask,cos,sin,adaln,rows):
    """Evaluate an arbitrary subset of queries against all current keys."""
    a=block.attention
    if 'qkv' in a or not block.modulation or a.head_chunk:
        raise ValueError('selected block requires unfused, unchunked QKV and modulation')
    scale_msa,gate_msa,scale_mlp,gate_mlp=mx.split(block.adaLN_modulation[0](adaln)[:,None,:],4,axis=-1)
    inp=block._mod_norm(block.attention_norm1,x,1+scale_msa)
    b,l,_=inp.shape; n=len(rows);d=a.head_dim;h=a.n_heads
    q=a.to_q(inp[:,rows]).reshape(b,n,h,d)
    k=a.to_k(inp).reshape(b,l,h,d)
    v=a.to_v(inp).reshape(b,l,h,d)
    qc,qs=cos[rows],sin[rows]
    if FUSED and 'norm_q' in a and kernels.supported(q,a.norm_q.weight):
        q=kernels.qk_norm_rope(q,a.norm_q.weight,qc,qs,a.norm_q.eps)
        k=kernels.qk_norm_rope(k,a.norm_k.weight,cos,sin,a.norm_k.eps)
    else:
        if 'norm_q' in a:q,k=a.norm_q(q),a.norm_k(k)
        q=apply_rope(q.transpose(0,2,1,3),qc,qs)
        k=apply_rope(k.transpose(0,2,1,3),cos,sin)
    v=v.transpose(0,2,1,3)
    if mask is not None and mask.shape[-2]==l:mask=mx.take(mask,rows,axis=-2)
    if a.fp16_attention and q.dtype==mx.bfloat16:
        o=kernels.scaled_fp16_attention(q,k,v,scale=d**-.5,mask=mask)
    else:o=mx.fast.scaled_dot_product_attention(q,k,v,scale=d**-.5,mask=mask)
    o=a.to_out[0](o.transpose(0,2,1,3).reshape(b,n,h*d))
    y=block._mod_norm(block.attention_norm2,o,mx.tanh(gate_msa),x[:,rows])
    ff=block.feed_forward(block._mod_norm(block.ffn_norm1,y,1+scale_mlp))
    return block._mod_norm(block.ffn_norm2,ff,mx.tanh(gate_mlp),y)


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

    def run(self,i,block,x,mask,cos,sin,ad,n,frame_tokens,force,step):
        if self.eligible is None:self.configure(x,n)
        if i not in self.eligible:
            y=block(x,mask,cos,sin,ad);mx.eval(y)
            self.log.append(dict(step=step,block=i,total=x.shape[1],reused=0,eligible=False))
            return y
        t=time.perf_counter()
        sig=signature(x,n);mx.eval(sig)
        old=self.entries.pop(i,None)
        reused=np.empty(0,dtype=np.int32);candidate=reused;diagnostics={}
        if old is not None:
            prev,res=old
            score=mx.mean(mx.abs(sig-prev),axis=-1)/mx.maximum(mx.mean(mx.abs(prev),axis=-1),1e-6)
            scores=np.asarray(score[0])
            candidate=select_reuse(scores,frame_tokens,self.fraction,self.threshold)
            diagnostics.update(score_median=float(np.median(scores)),score_p90=float(np.quantile(scores,.9)),
                               candidate_rows=len(candidate))
            if not force:reused=candidate
        if len(reused):
            active=np.setdiff1d(np.arange(x.shape[1],dtype=np.int32),reused,assume_unique=True)
            y=selected_block(block,x,mask,cos,sin,ad,mx.array(active))
            r=mx.array(reused)
            cached=(x[:,r].astype(mx.float32)+res[:,r].astype(mx.float32)).astype(x.dtype)
            order=mx.array(np.argsort(np.concatenate([active,reused])).astype(np.int32))
            y=mx.concatenate([y,cached],axis=1)[:,order]
            mx.eval(y)
            # No consecutive reuse: next step for this block must refresh.
        else:
            y=block(x,mask,cos,sin,ad);mx.eval(y)
            residual=(y[:,:n].astype(mx.float32)-x[:,:n].astype(mx.float32)).astype(x.dtype)
            mx.eval(residual);self.entries[i]=(sig,residual)
            if force and len(candidate):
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
                             eligible=True,forced=force,seconds=time.perf_counter()-t,**diagnostics))
        return y

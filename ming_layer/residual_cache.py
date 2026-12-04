"""Experimental first-block residual cache for adjacent diffusion steps.

One cache per CFG branch or fixed batch. The first joint block always runs.
If its residual is sufficiently stable, approximate the remaining blocks
using the residual from the last full evaluation. This is not mathematically
equivalent, and is disabled by default.
"""
import math
import mlx.core as mx

class BlockResidualCache:
    def __init__(self,threshold,max_hits=1,frame_guard=False):
        if not math.isfinite(threshold) or threshold<=0:raise ValueError("threshold must be finite and positive")
        if max_hits<1:raise ValueError("max_hits must be positive")
        self.threshold=threshold;self.max_hits=max_hits;self.frame_guard=frame_guard
        self.first=None;self.rest=None;self.hits=0;self.log=[]

    def probe(self,before,after,n_out,*,force=False,step=None,frame_tokens=None,keep_all=False):
        first=after.astype(mx.float32)-before.astype(mx.float32)
        mx.eval(first)
        score=None;group_scores=None
        if self.first is not None and self.first.shape==first.shape:
            delta=mx.abs(first-self.first)
            magnitude=mx.abs(self.first)
            score=float((mx.mean(delta)/mx.maximum(mx.mean(magnitude),1e-8)).item())
            # A global mean can hide changes in one foreground layer or CFG
            # branch. Keep each output frame (including frame 0), reference,
            # and caption/padding tail as separate groups for each batch row.
            if frame_tokens is not None:
                if frame_tokens<=0 or n_out%frame_tokens or n_out>first.shape[1]:
                    raise ValueError("invalid frame partition")
                bounds=list(range(0,n_out+1,frame_tokens))
                if n_out<first.shape[1]:
                    bounds.append(min(n_out+frame_tokens,first.shape[1]))
                    if bounds[-1]<first.shape[1]:bounds.append(first.shape[1])
                groups=[]
                for lo,hi in zip(bounds,bounds[1:]):
                    num=mx.mean(delta[:,lo:hi],axis=(1,2))
                    den=mx.mean(magnitude[:,lo:hi],axis=(1,2))
                    groups.append(num/mx.maximum(den,1e-8))
                group_scores=mx.stack(groups,axis=1).tolist()
        worst=max((v for row in group_scores for v in row),default=score) if group_scores is not None else score
        if group_scores is not None and any(not math.isfinite(v) for row in group_scores for v in row):worst=math.inf
        decision=max(score,worst) if score is not None and self.frame_guard else score
        hit=not force and decision is not None and math.isfinite(decision) and decision<=self.threshold and self.hits<self.max_hits
        self.log.append(dict(step=step,score=score if score is None or math.isfinite(score) else None,
            group_scores=[[v if math.isfinite(v) else None for v in row] for row in group_scores] if group_scores is not None else None,
            worst_group=worst if worst is None or math.isfinite(worst) else None,
            decision_score=decision if decision is None or math.isfinite(decision) else None,hit=hit,forced=force))
        if hit:
            self.hits+=1
            result=((after if keep_all else after[:,:n_out]).astype(mx.float32)+self.rest).astype(after.dtype)
            mx.eval(result)
            return result,first
        return None,first

    def update(self,first,after_first,final,n_out,*,keep_all=False):
        self.first=first
        self.rest=(final if keep_all else final[:,:n_out]).astype(mx.float32)-(after_first if keep_all else after_first[:,:n_out]).astype(mx.float32)
        mx.eval(self.first,self.rest)
        self.hits=0


class GroupedResidualCache:
    """Independent contiguous groups; all reference/caption states survive each hit."""
    def __init__(self,threshold,group_size,block_count):
        if type(group_size) is not int or group_size<2 or block_count<2:
            raise ValueError("group size and block count must be >= 2")
        self.group_size=group_size
        self.block_count=block_count
        self.groups={i:BlockResidualCache(threshold,max_hits=1,frame_guard=True)
                     for i in range(0,block_count,group_size) if min(group_size,block_count-i)>1}
        if not self.groups:raise ValueError("no cacheable groups")
        self.log={str(i):c.log for i,c in self.groups.items()}
        self.calls=[]

    def range(self,i):
        start=i//self.group_size*self.group_size
        return start,min(start+self.group_size,self.block_count)-1

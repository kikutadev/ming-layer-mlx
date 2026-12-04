"""Per-head shared compact key sets: actual native attention, no runtime changes."""
import argparse,json,statistics,time,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from tools.probe_attention_sparsity import capture
from tools.probe_kv_pool import error


def query_samples(length,generated,frame,per_frame):
    if generated%frame or not 0<generated<length:raise ValueError('invalid frames')
    regions=[(i,i+frame) for i in range(0,generated,frame)]+[(generated,length)]
    return mx.array(np.unique(np.concatenate([np.linspace(a,b-1,min(per_frame,b-a),dtype=np.int32) for a,b in regions])))


def importance(q,k,rows,generated):
    # Average and peak mass across stratified queries. Scores are computed
    # against every key, including the mandatory reference/caption region.
    probs=mx.softmax((q[rows].astype(mx.float32)@k.astype(mx.float32).T)*q.shape[-1]**-.5,axis=-1)
    scores=mx.mean(probs,axis=0)+mx.max(probs,axis=0)/math.sqrt(len(rows))
    return scores[:generated],probs


def compact_indices(scores,length,generated,fraction):
    if not 0<fraction<=1:raise ValueError('invalid key fraction')
    count=max(1,math.ceil(generated*fraction))
    keep=mx.argsort(-scores)[:count]
    return mx.concatenate([mx.sort(keep),mx.arange(generated,length,dtype=mx.int32)])


def attention(q,k,v,indices=None):
    if indices is not None:k,v=k[indices],v[indices]
    return mx.fast.scaled_dot_product_attention(q[None,None],k[None,None],v[None,None],scale=q.shape[-1]**-.5)[0,0]


def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('run',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--samples',type=int,default=8);a=p.parse_args()
    r=json.loads((a.run/'result.json').read_text());frame=math.prod(r['bucket'])//256
    mx.set_cache_limit(256<<20)
    report=dict(scope='Actual first positive joint block, all heads, full query outputs. Shared per-head compact key set; stratified queries select keys, all reference/caption keys mandatory. No temporal or whole-image quality claim.',heads=[],samples_per_region=a.samples)
    for i,q,k,v,n in capture(a.source,a.run):
        L=len(q);rows=query_samples(L,n,frame,a.samples)
        ref=attention(q,k,v);mx.eval(ref)
        scores,probs=importance(q,k,rows,n);mx.eval(scores,probs)
        results={}
        def timed(fn):
            y=fn();mx.eval(y)
            t=time.perf_counter();y=fn();mx.eval(y)
            return time.perf_counter()-t
        dense_s=timed(lambda:attention(q,k,v))
        for f in (.25,.5,.75,.9):
            ix=compact_indices(scores,L,n,f);y=attention(q,k,v,ix);mx.eval(y)
            mass=mx.sum(probs[:,ix],axis=-1)
            row=dict(key_fraction=len(ix)/L,relative_rmse=error(ref,y),sampled_mass_mean=float(mx.mean(mass).item()),sampled_mass_min=float(mx.min(mass).item()))
            def run():
                sc,_=importance(q,k,rows,n)
                return attention(q,k,v,compact_indices(sc,L,n,f))
            row['seconds_including_selection']=timed(run)
            results[str(f)]=row
        report['heads'].append(dict(head=i,dense_s=dense_s,results=results))
        report['tokens']=L;report['generated_tokens']=n
        print(i,{f:(round(x['relative_rmse'],4),round(x['seconds_including_selection'],4)) for f,x in results.items()},flush=True)
        a.out.write_text(json.dumps(report,indent=2)+'\n')
    report['complete']=len(report['heads'])==30
    report['summary']={}
    for f in (.25,.5,.75,.9):
        rs=[h['results'][str(f)] for h in report['heads']]
        report['summary'][str(f)]=dict(mean_relative_rmse=statistics.mean(x['relative_rmse'] for x in rs),max_relative_rmse=max(x['relative_rmse'] for x in rs),heads_below_5_percent=sum(x['relative_rmse']<=.05 for x in rs),summed_head_time_ratio=sum(h['dense_s'] for h in report['heads'])/sum(x['seconds_including_selection'] for x in rs),key_fraction=rs[0]['key_fraction'])
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(report['summary'],flush=True)
if __name__=='__main__':main()

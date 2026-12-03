"""Real checkpoint first joint block, exactness and transient active-memory peak."""
import argparse,gc,json,statistics,time
from pathlib import Path
import mlx.core as mx
from bench_common import capture_block,error
from ming_layer.optimization import fuse_block

p=argparse.ArgumentParser()
p.add_argument('--resolution',type=int,default=1024,choices=[512,1024])
p.add_argument('--repeats',type=int,default=3)
p.add_argument('--concurrent',action='store_true')
p.add_argument('--report',type=Path,required=True)
a=p.parse_args()
cap,weights,make,prepare=capture_block(a.resolution)
b=make(mx.bfloat16);fuse_block(b);b.feed_forward.chunk_size=2048
f=prepare(b,mx.bfloat16)
modes={'baseline':(False,False),'packed_qkv':(True,False),'mod_norm':(False,True),'both':(True,True)}
def compute(name):
    b.attention.packed_qkv,b.fused_mod_norm=modes[name]
    y=f();mx.eval(y);return y
ref=compute('baseline')
r={}
for name in modes:
    y=compute(name)
    r[name]=dict(error=error(ref,y),exact=bool(mx.array_equal(ref,y).item()),extra_peak_gib=[],seconds=[])
    del y
del ref
for rep in range(a.repeats):
    for name in (list(modes) if rep%2==0 else list(reversed(modes))):
        gc.collect();mx.clear_cache()
        resident=mx.get_active_memory();mx.reset_peak_memory()
        start=time.perf_counter();y=compute(name)
        r[name]['seconds'].append(time.perf_counter()-start)
        r[name]['extra_peak_gib'].append((mx.get_peak_memory()-resident)/2**30)
        del y
for result in r.values():
    result['median_extra_peak_gib']=statistics.median(result['extra_peak_gib'])
    if a.concurrent:del result['seconds']
    else:result['median_seconds']=statistics.median(result['seconds'])
out=dict(scope='real checkpoint and actual first joint block input, fused BF16 projections and 2048-token FFN chunk, additional active memory above resident; not full model',resolution=a.resolution,shape=list(cap['x'].shape),concurrent_gpu_work=a.concurrent,modes=r)
a.report.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps(out,indent=2),flush=True)

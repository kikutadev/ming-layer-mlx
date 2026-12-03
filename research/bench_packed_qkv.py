"""Full-size QKV layout test using real layer-0 norm weights.

Synthetic projection output (not captured activation). Peak measured above
resident memory. Timing only meaningful when run on an otherwise idle GPU.
"""
import argparse,gc,json,sys,time,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from ming_layer.kernels import qk_norm_rope,packed_qkv_norm_rope

p=argparse.ArgumentParser()
p.add_argument('--tokens',type=int,default=21312)
p.add_argument('--repeats',type=int,default=3)
p.add_argument('--concurrent',action='store_true')
p.add_argument('--report',type=Path,required=True)
a=p.parse_args()
mx.set_cache_limit(64<<20)
weights=mx.load('weights/dit/ming_image_0.2_design_layer_bf16.safetensors')
qw=weights['layers.0.attention.q_norm.weight'];kw=weights['layers.0.attention.k_norm.weight']
mx.eval(qw,kw);del weights;gc.collect();mx.clear_cache()
L=a.tokens;H=30
mx.random.seed(42)
x=mx.random.normal((1,L,3*H*128),dtype=mx.bfloat16)
angles=mx.random.normal((L,64))
c,s=mx.cos(angles),mx.sin(angles);mx.eval(x,c,s)
def split():
    q,k,v=(t.reshape(1,L,H,128) for t in mx.split(x,3,-1))
    return qk_norm_rope(q,qw,c,s,1e-5),qk_norm_rope(k,kw,c,s,1e-5),mx.contiguous(v.transpose(0,2,1,3))
def packed():return packed_qkv_norm_rope(x,qw,kw,c,s,1e-5,H)
u=split();v=packed();mx.eval(u,v)
exact=[bool(mx.array_equal(i,j).item()) for i,j in zip(u,v)]
assert all(exact),exact
del u,v
modes={'split':split,'packed':packed};r={k:dict(seconds=[],extra_peak_gib=[]) for k in modes}
for rep in range(a.repeats):
    for k in (list(modes) if rep%2==0 else list(reversed(modes))):
        gc.collect();mx.clear_cache();resident=mx.get_active_memory();mx.reset_peak_memory()
        t=time.perf_counter();y=modes[k]();mx.eval(y)
        r[k]['seconds'].append(time.perf_counter()-t)
        r[k]['extra_peak_gib'].append((mx.get_peak_memory()-resident)/2**30)
        del y
for v in r.values():
    v['median_extra_peak_gib']=statistics.median(v['extra_peak_gib'])
    if not a.concurrent:v['median_seconds']=statistics.median(v['seconds'])
    else:del v['seconds']
result=dict(scope='synthetic projection output at actual 1024 sequence shape with real first-layer RMSNorm weights; identical contiguous BHLD outputs',shape=list(x.shape),exact=exact,concurrent_gpu_work=a.concurrent,modes=r)
a.report.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

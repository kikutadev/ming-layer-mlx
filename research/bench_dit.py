"""Real checkpoint, cafe 512/3-layer, fixed first-step latent and CFG conditions."""
import gc, json, time, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from PIL import Image
from ming_layer.pipeline import load_dit, reference_latent, config, bucket
from ming_layer.torch_rng import randn
from ming_layer.scheduler import FlowMatchEuler

mx.set_cache_limit(256<<20)
im=Image.open('../living-illustration/assets/original.png')
ref=reference_latent(im,bucket(im.height,im.width,512))
_,c,h,w=ref.shape
data=mx.load('weights/cafe-conditions.safetensors')
d=load_dit()
pos=d.encode_condition(data['cond']);neg=d.encode_condition(mx.zeros_like(data['cond']))
pos2=data['cond2'];neg2=mx.zeros_like(pos2)
x=mx.array(randn((4,c,h,w),42).transpose(1,0,2,3)[None]).astype(mx.bfloat16)
ts,_=FlowMatchEuler(config('scheduler/scheduler_config.json')).schedule(12,(h//2)*(w//2))
t=mx.array([(1000-float(ts[0]))/1000],dtype=mx.float32)
mx.eval(pos,neg,pos2,neg2,x,t,ref)
def seq(p=None,n=None):
    a=d(x,t,pos,pos2,ref,prepared_context=p);mx.eval(a)
    b=d(x,t,neg,neg2,ref,prepared_context=n);mx.eval(b)
    return a+2*(a-b)
def timed(name,f):
    gc.collect();mx.clear_cache();mx.reset_peak_memory();start=time.perf_counter()
    z=f();mx.eval(z)
    result={'seconds':time.perf_counter()-start,'peak_gib':mx.get_peak_memory()/2**30}
    print(name,result,flush=True)
    return z,result
# Warm up actual sequence shape; discard output to avoid retaining activations.
_,warm=timed('warmup',seq);del _
base,baseline=timed('sequential_baseline',seq)
start=time.perf_counter()
p=d.prepare_context(pos,pos2,h,w,5);n=d.prepare_context(neg,neg2,h,w,5);mx.eval(p,n)
prep=time.perf_counter()-start
cached,cache=timed('sequential_cached',lambda:seq(p,n))
cache['context_prepare_s']=prep
cache['exact']=bool(mx.array_equal(base,cached).item())
assert cache['exact']
del cached
# Compare batch CFG against sequential; no default adoption without numerical/quality assessment.
def batch():
    a=d(mx.concatenate([x,x]),mx.concatenate([t,t]),mx.concatenate([pos,neg]),mx.concatenate([pos2,neg2]),mx.concatenate([ref,ref]),prepared_context=mx.concatenate([p,n]))
    return a[:1]+2*(a[:1]-a[1:])
bat,batchinfo=timed('batched_cached',batch)
delta=(base-bat).astype(mx.float32)
batchinfo.update(mae=float(mx.mean(mx.abs(delta)).item()),max_abs=float(mx.max(mx.abs(delta)).item()),rmse=float(mx.sqrt(mx.mean(delta**2)).item()),exact=bool(mx.array_equal(base,bat).item()))
report={'scope':'one denoising step, real 608x416 3-layer cafe, 12-step schedule, BF16 DiT, CFG2, seed42, same inputs; not end-to-end','warmup':warm,'baseline':baseline,'cached':cache,'batched':batchinfo}
Path('research/dit-step-bench.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)

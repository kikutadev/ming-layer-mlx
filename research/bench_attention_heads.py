"""Attention head partitioning at real 1024 and 11-layer 512 sequence shapes.
The weights are the real first joint block, input is a deterministic synthetic
BF16 activation for the exact joint sequence length, not a captured denoiser
activation. Measure identical attention outputs and active peak above resident.
"""
import argparse,gc,json,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from ming_layer.dit import Attention
from ming_layer.pipeline import WEIGHTS,config,studio_to_official
from bench_common import error
from bench_encoder_matrix import process_memory
p=argparse.ArgumentParser()
p.add_argument('--tokens',type=int,nargs='+',default=[13376,21312])
p.add_argument('--repeats',type=int,default=2)
p.add_argument('--report',type=Path,required=True)
a=p.parse_args()
cfg=config('transformer/config.json')
raw=mx.load(str(WEIGHTS/'dit/ming_image_0.2_design_layer_bf16.safetensors'))
prefix='layers.0.attention.'
weights=studio_to_official({k:v for k,v in raw.items() if k.startswith(prefix)})
del raw
layer=Attention(cfg['dim'],cfg['n_heads'],cfg['qk_norm'],cfg['norm_eps'])
layer.load_weights([(k[len(prefix):],v) for k,v in weights.items()],strict=True)
del weights
mx.eval(layer.parameters());mx.set_cache_limit(128<<20);mx.random.seed(123)
report=dict(scope='real checkpoint first joint Attention weights; synthetic activation at measured joint sequence lengths, not full block or full denoising; warmed alternating mode comparison',cases={})
for L in a.tokens:
    x=mx.random.normal((1,L,cfg['dim']),dtype=mx.bfloat16)
    angles=mx.random.normal((L,64));c,s=mx.cos(angles),mx.sin(angles);mx.eval(x,c,s)
    modes=(0,15,10,5)
    def compute(n):
        layer.head_chunk=n;y=layer(x,None,c,s);mx.eval(y);return y
    ref=compute(0);results={}
    for n in modes:
        y=compute(n)
        results[str(n)]=dict(error=error(ref,y),exact=bool(mx.array_equal(ref,y).item()),seconds=[],extra_peak_gib=[])
        del y
    del ref
    for i in range(a.repeats):
        for n in modes if i%2==0 else reversed(modes):
            gc.collect();mx.clear_cache();resident=mx.get_active_memory();mx.reset_peak_memory()
            t=time.perf_counter();y=compute(n)
            results[str(n)]['seconds'].append(time.perf_counter()-t)
            results[str(n)]['extra_peak_gib'].append((mx.get_peak_memory()-resident)/2**30)
            del y
    for k,r in results.items():
        r['median_s']=statistics.median(r['seconds']);r['median_extra_peak_gib']=statistics.median(r['extra_peak_gib'])
        print(L,k,r,flush=True)
    report['cases'][str(L)]=results
    report['process']=process_memory()
    a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    del x,angles,c,s;gc.collect();mx.clear_cache()

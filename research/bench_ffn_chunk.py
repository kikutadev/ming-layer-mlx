"""Real 1024 first-block FFN input; tokenwise chunking vs unchunked BF16."""
import gc,json,statistics,time
from pathlib import Path
import mlx.core as mx
from bench_common import capture_block,error
from ming_layer.optimization import fuse_block
cap,weights,make,prepare=capture_block(1024)
b=make(mx.bfloat16);fuse_block(b)
x=cap['x'];ad=cap['adaln']
mod=b.adaLN_modulation[0](ad)[:,None,:];sm,gm,sf,gf=mx.split(mod,4,-1)
inp=b.attention_norm1(x)*(1+sm)
a=b.attention(inp,cap['mask'],cap['cos'],cap['sin'])
x=x+mx.tanh(gm)*b.attention_norm2(a)
ffnin=b.ffn_norm1(x)*(1+sf);mx.eval(ffnin)
f=b.feed_forward
# Free all tensors except the block weights and actual FFN input.
del cap,weights,make,prepare,x,ad,mod,sm,gm,sf,gf,inp,a
gc.collect();mx.clear_cache()
ref=f(ffnin);mx.eval(ref)
modes={}
for chunk in [0,2048,4096,8192]:
    f.chunk_size=chunk;y=f(ffnin);mx.eval(y)
    modes[chunk]=dict(error=error(ref,y),exact=bool(mx.array_equal(ref,y).item()),seconds=[],extra_peak_gib=[])
    del y
for rep in range(3):
    order=list(modes) if rep%2==0 else list(reversed(modes))
    for chunk in order:
        f.chunk_size=chunk;gc.collect();mx.clear_cache()
        resident=mx.get_active_memory();mx.reset_peak_memory()
        t=time.perf_counter();y=f(ffnin);mx.eval(y)
        modes[chunk]['seconds'].append(time.perf_counter()-t)
        modes[chunk]['extra_peak_gib'].append((mx.get_peak_memory()-resident)/2**30)
        del y
for chunk,r in modes.items():
    r['median_s']=statistics.median(r['seconds']);r['median_extra_peak_gib']=statistics.median(r['extra_peak_gib'])
    print(chunk,r,flush=True)
Path('research/dit-ffn-chunk-1024.json').write_text(json.dumps(dict(scope='actual 1024 FFN activation only, extra active MLX peak above resident',shape=list(ffnin.shape),modes=modes),indent=2,allow_nan=False)+'\n')

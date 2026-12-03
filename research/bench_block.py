"""Reproducible actual first-block benchmark; capture the original weights and activation."""
import gc,json,time,statistics
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from bench_common import capture_block,error,bench
from ming_layer.quantize import quantize_module
captured,weights,make,prepare=capture_block()
report={'scope':'actual first joint block input, 608x416 3-layer cafe, positive CFG branch, 3 warmed repetitions','shape':list(captured['x'].shape),'modes':{}}
base=make(mx.bfloat16);ref,stats=bench(prepare(base,mx.bfloat16));stats['parameter_gib']=sum(v.nbytes for _,v in tree_flatten(base.parameters()))/2**30;report['modes']['bf16']=stats;print('bf16',stats,flush=True)
# Isolate Attention and FFN at actual input shape.
x=captured['x'];ad=captured['adaln'];mod=base.adaLN_modulation[0](ad)[:,None,:];sm,gm,sf,gf=mx.split(mod,4,-1)
attin=base.attention_norm1(x)*(1+sm)
a=base.attention(attin,captured['mask'],captured['cos'],captured['sin'])
y=x+mx.tanh(gm)*base.attention_norm2(a);ffnin=base.ffn_norm1(y)*(1+sf)
mx.eval(attin,ffnin)
for name,f in [('attention',lambda:base.attention(attin,captured['mask'],captured['cos'],captured['sin'])),('ffn',lambda:base.feed_forward(ffnin))]:
    _,s=bench(f);report[name]=s;print(name,s,flush=True)
del base,x,ad,mod,sm,gm,sf,gf,attin,a,y,ffnin,_;gc.collect();mx.clear_cache()
for name,dtype,bits in [('fp16',mx.float16,None),('q8',mx.bfloat16,8),('q6',mx.bfloat16,6),('q4',mx.bfloat16,4)]:
    b=make(dtype)
    if bits:
        # Prefix to match production quantization predicate.
        class Wrapper(nn.Module):
            def __init__(self,b):super().__init__();self.layers=[b]
        wrap=Wrapper(b);quantize_module(wrap,'dit',bits,64);b=wrap.layers[0];mx.eval(b.parameters())
    out,s=bench(prepare(b,dtype));s.update(error(ref,out))
    s['parameter_gib']=sum(v.nbytes for _,v in tree_flatten(b.parameters()))/2**30
    report['modes'][name]=s;print(name,s,flush=True)
    del b,out
    if bits:del wrap
    gc.collect();mx.clear_cache()
    Path('research/dit-block-bench.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

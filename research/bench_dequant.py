"""Reproducible actual first-block benchmark; capture the original weights and activation."""
import gc,json,time,statistics
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from bench_common import capture_block,error,bench
from ming_layer.quantize import quantize_module
captured,weights,make,prepare=capture_block()
from ming_layer.optimization import fuse_block,use_dequant_block
report={'scope':'actual first joint block input, BF16 baseline versus Q8/Q6/Q4 packed and dequantized dense execution; alternating warmed repeats','shape':list(captured['x'].shape),'modes':{}}
modes={}
base=make(mx.bfloat16);fuse_block(base);modes['bf16']=prepare(base,mx.bfloat16)
ref=modes['bf16']();mx.eval(ref)
for bits in (8,6,4):
    b=make(mx.bfloat16);fuse_block(b)
    class Wrapper(nn.Module):
        def __init__(self,b):super().__init__();self.layers=[b]
    w=Wrapper(b);quantize_module(w,'dit',bits,64);mx.eval(b.parameters())
    modes[f'q{bits}_packed']=prepare(b,mx.bfloat16)
    # separate module object, shares the packed tensor arrays; no copy of weights
    q=make(mx.bfloat16);fuse_block(q);qw=Wrapper(q);quantize_module(qw,'dit',bits,64)
    q.load_weights(list(tree_flatten(b.parameters())),strict=True)
    use_dequant_block(q);mx.eval(q.parameters())
    modes[f'q{bits}_dequant']=prepare(q,mx.bfloat16)
    del w,qw,b,q
for name,fn in modes.items():
    z=fn();mx.eval(z);report['modes'][name]=dict(error=error(ref,z),seconds=[])
for rep in range(4):
    for name in (list(modes) if rep%2==0 else list(reversed(modes))):
        start=time.perf_counter();out=modes[name]();mx.eval(out);report['modes'][name]['seconds'].append(time.perf_counter()-start)
for name,s in report['modes'].items():
    s['median_s']=statistics.median(s['seconds']);print(name,s,flush=True)
Path('research/dit-dequant-bench.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

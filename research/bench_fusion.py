"""Reproducible actual first-block benchmark; capture the original weights and activation."""
import gc,json,time,statistics
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from bench_common import capture_block,error,bench
from ming_layer.quantize import quantize_module
captured,weights,make,prepare=capture_block()
from ming_layer.optimization import fuse_block
import ming_layer.dit as dt
report={'scope':'actual captured joint block, warmed, alternating order, BF16','shape':list(captured['x'].shape),'modes':{}}
modes={}
for name,qkv,ffn in [('baseline',False,False),('qkv',True,False),('gate_up',False,True),('both',True,True)]:
    b=make(mx.bfloat16);fuse_block(b,qkv=qkv,gate_up=ffn)
    modes[name]=prepare(b,mx.bfloat16)
    z=modes[name]();mx.eval(z)
    if name=='baseline':ref=z
    report['modes'][name]=dict(error=error(ref,z),exact=bool(mx.array_equal(ref,z).item()),seconds=[])
for rep in range(4):
    order=list(modes) if rep%2==0 else list(reversed(modes))
    for name in order:
        start=time.perf_counter();out=modes[name]();mx.eval(out)
        report['modes'][name]['seconds'].append(time.perf_counter()-start)
for name,s in report['modes'].items():
    s['median_s']=statistics.median(s['seconds'])
    print(name,s,flush=True)
Path('research/dit-fusion-bench.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

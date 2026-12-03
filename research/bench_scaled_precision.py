"""Actual first joint block, FP16 compute with bounded inputs/outputs."""
import gc,json,statistics,time
from pathlib import Path
import mlx.core as mx
from bench_common import capture_block,error
from ming_layer.optimization import fuse_block,convert_fp16_block

for resolution in (512,1024):
    cap,weights,make,prepare=capture_block(resolution)
    modes={}
    for name,half_projection,half_attention in (
        ('bf16',False,False),
        ('fp16_attention',False,True),
        ('scaled_fp16_projection',True,False),
        ('both',True,True)):
        block=make(mx.bfloat16);fuse_block(block)
        if half_projection:convert_fp16_block(block)
        block.attention.fp16_attention=half_attention
        modes[name]=prepare(block,mx.bfloat16)
    ref=modes['bf16']();mx.eval(ref)
    results={}
    for name,fn in modes.items():
        y=fn();mx.eval(y)
        results[name]=dict(error=error(ref,y),exact=bool(mx.array_equal(ref,y).item()),seconds=[])
    del y
    for rep in range(4):
        for name in (list(modes) if rep%2==0 else list(reversed(modes))):
            start=time.perf_counter();y=modes[name]();mx.eval(y)
            results[name]['seconds'].append(time.perf_counter()-start)
    for name,r in results.items():
        r['median_s']=statistics.median(r['seconds'])
        print(resolution,name,r,flush=True)
    Path(f'research/dit-scaled-precision-{resolution}.json').write_text(json.dumps(dict(resolution=resolution,scope='actual first block, fused projection; four interleaved warmed evaluations',shape=list(cap['x'].shape),modes=results),indent=2,allow_nan=False)+'\n')
    del cap,weights,make,prepare,block,modes,ref,y,fn
    gc.collect();mx.clear_cache()

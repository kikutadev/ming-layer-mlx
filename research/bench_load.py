"""Full-model resident and conversion peak; no inference and no persistent quantized copies."""
import json,time,gc,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from mlx.utils import tree_flatten
from ming_layer.pipeline import load_dit
mx.set_cache_limit(256<<20)
r={}
for bits in (None,8,6,4):
    gc.collect();mx.clear_cache();mx.reset_peak_memory()
    start=time.perf_counter()
    d=load_dit(bits=bits,fused=bits is not None,quant_execution='dequant' if bits else 'packed')
    mx.eval(d.parameters())
    r['bf16' if bits is None else f'q{bits}']=dict(seconds=time.perf_counter()-start,active_gib=mx.get_active_memory()/2**30,peak_gib=mx.get_peak_memory()/2**30,parameter_gib=sum(v.nbytes for _,v in tree_flatten(d.parameters()))/2**30)
    print(bits,r['bf16' if bits is None else f'q{bits}'],flush=True)
    del d;gc.collect();mx.clear_cache()
Path('research/dit-load-bench.json').write_text(json.dumps(r,indent=2)+'\n')

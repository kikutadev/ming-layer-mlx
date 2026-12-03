"""GPU-to-GPU real-block test using the upstream math, not the full PyTorch pipeline."""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import time,json,statistics,gc
from pathlib import Path
import numpy as np
import mlx.core as mx
from bench_common import capture_block,error
import torch
import torch.nn.functional as F
assert torch.backends.mps.is_available()
captured,weights,make,prepare=capture_block()
b=make(mx.bfloat16);fn=prepare(b,mx.bfloat16)
ref=fn();mx.eval(ref)
ref_np=np.array(ref.astype(mx.float32))
def to_torch(x):return torch.from_numpy(np.array(x.astype(mx.float32))).to('mps',dtype=torch.bfloat16 if x.dtype==mx.bfloat16 else torch.float32)
w={k:to_torch(v) for k,v in weights.items()}
x=to_torch(captured['x']);ad=to_torch(captured['adaln'])
cos=to_torch(captured['cos'])[None,:,None,:];sin=to_torch(captured['sin'])[None,:,None,:]
def norm(x,k,eps=1e-5):
    xf=x.float();return (xf*torch.rsqrt(xf.square().mean(-1,keepdim=True)+eps)).to(x.dtype)*w[k+'.weight']
def linear(x,k):return F.linear(x,w[k+'.weight'],w.get(k+'.bias'))
def rope(x):
    z=x.float().reshape(*x.shape[:-1],-1,2);r,i=z.unbind(-1)
    return torch.stack((r*cos-i*sin,r*sin+i*cos),-1).flatten(-2).to(x.dtype)
@torch.inference_mode()
def forward():
    z=x
    sm,gm,sf,gf=linear(ad,'adaLN_modulation.0')[:,None].chunk(4,-1)
    ai=norm(z,'attention_norm1')*(1+sm)
    q,k,v=(linear(ai,'attention.to_'+n).reshape(*ai.shape[:2],30,128) for n in ('q','k','v'))
    q=rope(norm(q,'attention.norm_q')).transpose(1,2)
    k=rope(norm(k,'attention.norm_k')).transpose(1,2)
    v=v.transpose(1,2)
    a=F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=False)
    a=linear(a.transpose(1,2).reshape(*ai.shape),'attention.to_out.0')
    z=z+gm.tanh()*norm(a,'attention_norm2')
    ff=norm(z,'ffn_norm1')*(1+sf)
    out=linear(F.silu(linear(ff,'feed_forward.w1'))*linear(ff,'feed_forward.w3'),'feed_forward.w2')
    return z+gf.tanh()*norm(out,'ffn_norm2')
y=forward();torch.mps.synchronize()
a=y.float().cpu().numpy()
delta=ref_np-a
report=dict(scope='one actual first joint block, BF16, same activation and weights, PyTorch MPS functional upstream math (not official end-to-end pipeline)',torch_version=torch.__version__,shape=list(x.shape),cpu_fallback=False,mae=float(np.abs(delta).mean()),relative_rmse=float(np.sqrt(np.mean(delta**2))/np.sqrt(np.mean(ref_np**2))),finite=bool(np.isfinite(a).all()),timings={'mlx':[],'mps':[]})
del y
for j in range(3):
    for mode in ('mlx','mps') if j%2==0 else ('mps','mlx'):
        start=time.perf_counter()
        if mode=='mlx':o=fn();mx.eval(o);del o
        else:o=forward();torch.mps.synchronize();del o
        report['timings'][mode].append(time.perf_counter()-start)
report['median_s']={k:statistics.median(v) for k,v in report['timings'].items()}
report['mps_allocated_gib']=torch.mps.current_allocated_memory()/2**30
report['mps_driver_gib']=torch.mps.driver_allocated_memory()/2**30
Path('research/dit-mps-block.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2),flush=True)

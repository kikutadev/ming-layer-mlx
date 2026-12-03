"""Weight-layout transformations and memory-bounded block-wise quantization."""
import gc
import mlx.core as mx
import mlx.nn as nn

def fuse_block(block,*,qkv=True,gate_up=True):
    a=block.attention;f=block.feed_forward
    if qkv and 'qkv' not in a:
        d=a.to_q.weight.shape[1]
        w=mx.concatenate([a.to_q.weight,a.to_k.weight,a.to_v.weight],axis=0)
        mx.eval(w)
        a.qkv=nn.Linear(d,3*d,bias=False);a.qkv.weight=w
        del a.to_q,a.to_k,a.to_v
    if gate_up and 'gate_up' not in f:
        h,d=f.w1.weight.shape
        w=mx.concatenate([f.w1.weight,f.w3.weight],axis=0);mx.eval(w)
        f.gate_up=nn.Linear(d,2*h,bias=False);f.gate_up.weight=w
        del f.w1,f.w3
    return block

class DequantLinear(nn.Module):
    """Packed weights at rest; expand transiently for dense BF16 GEMM.
    Useful for long image sequences where the packed GEMM kernel is slower.
    """
    def __init__(self, linear):
        super().__init__()
        self.weight=linear.weight;self.scales=linear.scales;self.biases=linear.biases
        self.bits=linear.bits;self.group_size=linear.group_size;self.mode=linear.mode
        if "bias" in linear:self.bias=linear.bias
    def __call__(self,x):
        w=mx.dequantize(self.weight,self.scales,self.biases,group_size=self.group_size,bits=self.bits,mode=self.mode,dtype=x.dtype)
        y=x@w.T
        return y+self.bias if "bias" in self else y

def use_dequant_block(block):
    a=block.attention;f=block.feed_forward
    for m,names in [(a,("qkv","to_q","to_k","to_v")),(f,("gate_up","w1","w2","w3"))]:
        for name in names:
            if name in m and isinstance(m[name],nn.QuantizedLinear):
                setattr(m,name,DequantLinear(m[name]))
    if isinstance(a.to_out[0],nn.QuantizedLinear):
        a.to_out[0]=DequantLinear(a.to_out[0])
    return block

def optimize_dit(model,*,bits=None,fused=False,group_size=64,quant_execution="packed"):
    """Keep norms, AdaLN, embedding and final output BF16; release one block at a time."""
    if bits not in (None,4,6,8):raise ValueError("bits must be 4, 6, 8 or None")
    if quant_execution not in ("packed","dequant"):raise ValueError("invalid quant_execution")
    if quant_execution=="dequant" and not bits:raise ValueError("dequant requires quantization")
    for blocks in (model.noise_refiner,model.context_refiner,model.layers):
        for b in blocks:
            if fused:fuse_block(b)
            if bits:
                nn.quantize(b,group_size=group_size,bits=bits,class_predicate=lambda path,m:isinstance(m,nn.Linear) and (path.startswith('attention.') or path.startswith('feed_forward.')))
                mx.eval(b.parameters())
                if quant_execution=="dequant":use_dequant_block(b)
            gc.collect();mx.clear_cache()
    return model

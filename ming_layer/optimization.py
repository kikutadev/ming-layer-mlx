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

def enable_fp16_attention(model):
    """Enable only where the RMSNorm/RoPE mathematical Q/K bound fits FP16."""
    import math
    count=0
    for blocks in (model.noise_refiner,model.context_refiner,model.layers):
        for b in blocks:
            a=b.attention
            if "norm_q" not in a:continue
            # RMS normalized coordinate <= sqrt(D). Interleaved rotation
            # contributes at most sqrt(2), with extra rounding headroom.
            maximum=max(float(mx.max(mx.abs(n.weight.astype(mx.float32))).item()) for n in (a.norm_q,a.norm_k))
            if math.isfinite(maximum) and maximum*math.sqrt(2*a.head_dim)*2<65504:
                a.fp16_attention=True;count+=1
    return count

class ScaledFP16Linear(nn.Module):
    """FP16 GEMM with bounded dynamic range, BF16 inputs/outputs.

    Normalize each weight row by a power of two. For every input token,
    choose a power-of-two factor using the L1 bound of the stored rows,
    limiting the absolute FP16 output to <= 16384 before rescaling.
    Weight and input scale operations are evaluated in FP32.
    """
    def __init__(self, linear):
        super().__init__()
        if "bias" in linear:raise ValueError("scaled projection currently requires bias-free linear")
        w=linear.weight.astype(mx.float32)
        self.weight_scale=mx.power(2.0,mx.ceil(mx.log2(mx.maximum(mx.max(mx.abs(w),axis=-1),2.0**-30))))
        self.weight=(w/self.weight_scale[:,None]).astype(mx.float16)
        # Bound uses the actual rounded FP16 matrix, not its BF16 precursor.
        self.bound=mx.maximum(mx.max(mx.sum(mx.abs(self.weight.astype(mx.float32)),axis=-1)),1.)/16384.
        mx.eval(self.weight,self.weight_scale,self.bound)

    def __call__(self,x):
        from .kernels import scale_fp16_rows
        half,factor=scale_fp16_rows(x,self.bound)
        y=half@self.weight.T
        return ((y.astype(mx.float32)*factor)*self.weight_scale).astype(x.dtype)

def enable_fp16_projections(model):
    for blocks in (model.noise_refiner,model.context_refiner,model.layers):
        for b in blocks:
            convert_fp16_block(b)
            gc.collect();mx.clear_cache()

def convert_fp16_block(block):
    a=block.attention;f=block.feed_forward
    for m,names in [(a,("qkv","to_q","to_k","to_v")),(f,("gate_up","w1","w2","w3"))]:
        for name in names:
            if name in m and isinstance(m[name],nn.Linear):
                setattr(m,name,ScaledFP16Linear(m[name]))
    if isinstance(a.to_out[0],nn.Linear):a.to_out[0]=ScaledFP16Linear(a.to_out[0])
    return block

"""Fused Metal kernels for the DiT attention prologue.

qk_norm_rope: per-head RMSNorm (fp32 statistics) -> bf16 weight multiply ->
interleaved-pair RoPE in fp32 -> bf16, writing [B, H, L, D] directly from the
[B, L, H, D] projection output. One read + one write instead of ~8 passes.

Rounding points mirror upstream exactly:
  diffusers RMSNorm: (x.float() * rsqrt(mean(x^2)+eps)).to(bf16) * weight(bf16)
  apply_rotary_emb:  complex multiply in fp32, .type_as(bf16)
"""
from __future__ import annotations

import mlx.core as mx

_SRC = """
    uint gid = thread_position_in_grid.x;
    uint j = thread_position_in_threadgroup.x;      // pair index 0..63
    uint row = gid / 64;                             // row in [B, L, H]
    uint h = row % H;
    uint l = (row / H) % L;
    uint b = row / (H * L);
    float x0 = static_cast<float>(x[row * 128 + 2 * j]);
    float x1 = static_cast<float>(x[row * 128 + 2 * j + 1]);
    float ss = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float part[2];
    if (thread_index_in_simdgroup == 0) { part[simdgroup_index_in_threadgroup] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = metal::rsqrt((part[0] + part[1]) / 128.0f + eps[0]);
    bfloat16_t n0 = static_cast<bfloat16_t>(x0 * r) * w[2 * j];
    bfloat16_t n1 = static_cast<bfloat16_t>(x1 * r) * w[2 * j + 1];
    float y0 = static_cast<float>(n0), y1 = static_cast<float>(n1);
    float c = cosv[l * 64 + j], s = sinv[l * 64 + j];
    uint o = ((b * H + h) * L + l) * 128 + 2 * j;
    out[o] = static_cast<bfloat16_t>(y0 * c - y1 * s);
    out[o + 1] = static_cast<bfloat16_t>(y0 * s + y1 * c);
"""

_kernel = mx.fast.metal_kernel(
    name="ming_qk_norm_rope",
    input_names=["x", "w", "cosv", "sinv", "eps"],
    output_names=["out"],
    source=_SRC,
)


def supported(x, weight):
    return x.dtype == mx.bfloat16 and weight.dtype == mx.bfloat16 and x.shape[-1] == 128


def qk_norm_rope(x, weight, cos, sin, eps):
    """x: [B, L, H, 128] bf16; weight: [128] bf16; cos/sin: [L, 64] fp32 -> [B, H, L, 128] bf16."""
    B, L, H, D = x.shape
    return _kernel(
        inputs=[x, weight, cos, sin, mx.array([eps], mx.float32)],
        template=[("H", H), ("L", L)],
        grid=(B * L * H * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(B, H, L, D)],
        output_dtypes=[mx.bfloat16],
    )[0]

def scaled_fp16_attention(q,k,v,*,scale,mask=None):
    """Experimental mixed precision SDPA. Q/K are bounded by checked RMSNorm
    weights; scale V per batch/head by a power of two to avoid FP16 overflow.
    Softmax is FP32 inside MLX. Rescale in FP32 before BF16 rounding.
    """
    vmax=mx.max(mx.abs(v.astype(mx.float32)),axis=(-2,-1),keepdims=True)
    power=mx.maximum(0,mx.ceil(mx.log2(mx.maximum(vmax,1.0)/32768.0)))
    factor=mx.power(2.0,power)
    half_v=(v.astype(mx.float32)/factor).astype(mx.float16)
    out=mx.fast.scaled_dot_product_attention(q.astype(mx.float16),k.astype(mx.float16),half_v,scale=scale,mask=mask)
    return (out.astype(mx.float32)*factor).astype(q.dtype)

_SCALE_ROWS_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint j = thread_position_in_threadgroup.x;
    float maximum = 0.0f;
    for (uint c=j; c<D; c+=256) {
        maximum = metal::max(maximum,metal::abs(static_cast<float>(x[row*D+c])));
    }
    float m = simd_max(maximum);
    threadgroup float partial[8];
    if (thread_index_in_simdgroup==0) partial[simdgroup_index_in_threadgroup]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=0.0f;
    for (uint s=0;s<8;s++) m=metal::max(m,partial[s]);
    float factor=metal::exp2(metal::ceil(metal::log2(metal::max(m*bound[0],0x1.0p-30f))));
    if (j==0) scales[row]=factor;
    for (uint c=j;c<D;c+=256) half_x[row*D+c]=static_cast<half>(static_cast<float>(x[row*D+c])/factor);
"""
_scale_rows_kernel=mx.fast.metal_kernel(name="ming_scale_fp16_rows",input_names=["x","bound"],output_names=["half_x","scales"],source=_SCALE_ROWS_SRC)

def scale_fp16_rows(x,bound):
    """Fused dynamic power-of-two scaling for a dense half GEMM."""
    if x.dtype==mx.bfloat16 and mx.default_device()==mx.gpu:
        D=x.shape[-1];rows=x.size//D
        return _scale_rows_kernel(inputs=[x,bound.reshape(1)],template=[("D",D)],grid=(rows*256,1,1),threadgroup=(256,1,1),output_shapes=[x.shape,(*x.shape[:-1],1)],output_dtypes=[mx.float16,mx.float32])
    f=x.astype(mx.float32)
    scale=mx.power(2.0,mx.ceil(mx.log2(mx.maximum(mx.max(mx.abs(f),axis=-1,keepdims=True)*bound,2.0**-30))))
    return (f/scale).astype(mx.float16),scale

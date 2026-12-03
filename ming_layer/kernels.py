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

# Read the fused [B,L,3*H*128] GEMM result directly. Avoid materializing
# split Q/K inputs and transpose V into the final SDPA layout in the same pass.
_PACKED_QKV_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint j = thread_position_in_threadgroup.x;
    uint kind = row % 3;
    uint h = (row / 3) % H;
    uint l = (row / (3 * H)) % L;
    uint b = row / (3 * H * L);
    uint i = ((b * L + l) * 3 * H + kind * H + h) * 128 + 2*j;
    uint o = ((b * H + h) * L + l) * 128 + 2*j;
    if (kind == 2) {
        vo[o] = x[i]; vo[o+1] = x[i+1]; return;
    }
    float x0 = static_cast<float>(x[i]);
    float x1 = static_cast<float>(x[i+1]);
    float ss = simd_sum(x0*x0+x1*x1);
    threadgroup float part[2];
    if (thread_index_in_simdgroup == 0) part[simdgroup_index_in_threadgroup] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = metal::rsqrt((part[0]+part[1])/128.0f+eps[0]);
    bfloat16_t w0 = kind == 0 ? qw[2*j] : kw[2*j];
    bfloat16_t w1 = kind == 0 ? qw[2*j+1] : kw[2*j+1];
    bfloat16_t n0 = static_cast<bfloat16_t>(x0*r)*w0;
    bfloat16_t n1 = static_cast<bfloat16_t>(x1*r)*w1;
    float y0=static_cast<float>(n0), y1=static_cast<float>(n1);
    float c=cosv[l*64+j], s=sinv[l*64+j];
    bfloat16_t z0=static_cast<bfloat16_t>(y0*c-y1*s);
    bfloat16_t z1=static_cast<bfloat16_t>(y0*s+y1*c);
    if (kind == 0) { qo[o]=z0; qo[o+1]=z1; }
    else { ko[o]=z0; ko[o+1]=z1; }
"""
_packed_qkv_kernel=mx.fast.metal_kernel(
    name="ming_packed_qkv_norm_rope",input_names=["x","qw","kw","cosv","sinv","eps"],
    output_names=["qo","ko","vo"],source=_PACKED_QKV_SRC)

def packed_qkv_norm_rope(x,q_weight,k_weight,cos,sin,eps,heads):
    """Fused QKV projection output -> three contiguous BHLD arrays."""
    B,L,D=x.shape
    if D!=3*heads*128 or x.dtype!=mx.bfloat16:
        raise ValueError("packed QKV requires BF16 and head_dim=128")
    return _packed_qkv_kernel(
        inputs=[x,q_weight,k_weight,cos,sin,mx.array([eps],mx.float32)],
        template=[("H",heads),("L",L)],grid=(B*L*heads*3*64,1,1),threadgroup=(64,1,1),
        output_shapes=[(B,heads,L,128)]*3,output_dtypes=[mx.bfloat16]*3)

# Fuse tokenwise normalization and modulation/residual. Match the BF16
# rounding boundaries of RMSNorm -> multiply -> add rather than doing
# one high-precision expression with different semantics.
_MOD_NORM_SRC = """
    uint row = threadgroup_position_in_grid.x;
    uint j = thread_position_in_threadgroup.x;
    uint b = row / L;
    float ss = 0.0f;
    for (uint d=j; d<D; d+=256) {
        float v=static_cast<float>(x[row*D+d]);
        ss += v*v;
    }
    float sum=simd_sum(ss);
    threadgroup float part[8];
    if (thread_index_in_simdgroup==0) part[simdgroup_index_in_threadgroup]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=0.0f;
    for (uint k=0;k<8;k++) sum+=part[k];
    float inv=metal::rsqrt(sum/static_cast<float>(D)+eps[0]);
    for (uint d=j;d<D;d+=256) {
        uint i=row*D+d;
        bfloat16_t n=static_cast<bfloat16_t>(static_cast<float>(x[i])*inv)*w[d];
        bfloat16_t m=n*mod[b*D+d];
        if (RESIDUAL) out[i]=res[i]+m;
        else out[i]=m;
    }
"""
_mod_norm_kernel=mx.fast.metal_kernel(
    name="ming_modulated_rms_norm",input_names=["x","w","mod","res","eps"],
    output_names=["out"],source=_MOD_NORM_SRC)

def modulated_rms_norm(x,weight,mod,eps,residual=None):
    """BF16 [B,L,D] and per-batch [B,1,D] modulator; optional gated residual."""
    B,L,D=x.shape
    if not (x.dtype==weight.dtype==mod.dtype==mx.bfloat16 and weight.shape==(D,) and mod.shape==(B,1,D)):
        raise ValueError("unsupported modulated RMSNorm shape/dtype")
    if residual is not None and (residual.shape!=x.shape or residual.dtype!=x.dtype):
        raise ValueError("residual shape/dtype mismatch")
    # Match the selected MLX device. A Metal custom kernel may otherwise
    # execute on GPU even when the caller selected CPU for reference tests.
    if mx.default_device()!=mx.gpu:
        y=mx.fast.rms_norm(x,weight,eps)*mod
        return y if residual is None else residual+y
    return _mod_norm_kernel(
        inputs=[x,weight,mod,x if residual is None else residual,mx.array([eps],mx.float32)],
        template=[("L",L),("D",D),("RESIDUAL",residual is not None)],
        grid=(B*L*256,1,1),threadgroup=(256,1,1),
        output_shapes=[x.shape],output_dtypes=[mx.bfloat16])[0]

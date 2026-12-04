"""Ming-Image multi-frame single-stream DiT (Z-Image family) in MLX.

Transcribed from diffusion/transformer.py + diffusion/generator.py
(ConditionedTransformer / ToClipMLP). Module attribute names mirror the
PyTorch state-dict keys so convert.py is (almost) an identity mapping.

Precision follows upstream: timestep embedding, RoPE and all norms are
computed in float32; matmuls run in the weight dtype (bf16).
"""
from __future__ import annotations

import math

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import kernels

# Debug switches (defaults are the fast paths; outputs match the reference paths):
# MING_FUSED_ROPE=0 -> unfused qk-norm/RoPE, MING_DROP_PAD=0 -> mask padding instead of dropping it
# fused qk-norm + RoPE Metal kernel
FUSED = os.environ.get("MING_FUSED_ROPE", "1") != "0"
# drop zero_masked alignment padding instead of masking it (MING_DROP_PAD=0: reference path)
DROP_PAD = os.environ.get("MING_DROP_PAD", "1") != "0"

ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


class LayerNorm(nn.Module):
    """nn.LayerNorm with optional affine; statistics in float32."""

    def __init__(self, dim, eps=1e-5, affine=True):
        super().__init__()
        self.eps = eps
        if affine:
            self.weight = mx.ones((dim,))
            self.bias = mx.zeros((dim,))

    def __call__(self, x):
        w = self.weight if "weight" in self else None
        b = self.bias if "bias" in self else None
        return mx.fast.layer_norm(x, w, b, self.eps)


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / half)
    args = t[:, None].astype(mx.float32) * freqs[None]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, out_size, mid_size, freq_size=256):
        super().__init__()
        self.mlp = [nn.Linear(freq_size, mid_size), nn.SiLU(), nn.Linear(mid_size, out_size)]
        self.freq_size = freq_size

    def __call__(self, t):
        x = timestep_embedding(t, self.freq_size).astype(self.mlp[0].weight.dtype)
        for m in self.mlp:
            x = m(x)
        return x


def rope_cos_sin(pos_ids: np.ndarray, axes_dims, theta):
    """pos_ids: [L, n_axes] int. Returns cos, sin: [L, head_dim/2] float32.

    Matches RopeEmbedder.precompute_freqs_cis (float64 freqs, float32 angles).
    """
    angles = []
    for i, d in enumerate(axes_dims):
        freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
        ang = np.outer(pos_ids[:, i].astype(np.float64), freqs).astype(np.float32)
        angles.append(ang)
    ang = np.concatenate(angles, axis=-1)
    return mx.array(np.cos(ang)), mx.array(np.sin(ang))


def apply_rope(x, cos, sin):
    """x: [B, H, L, D]; interleaved complex pairs (view_as_complex layout)."""
    dt = x.dtype
    B, H, L, D = x.shape
    xf = x.astype(mx.float32).reshape(B, H, L, D // 2, 2)
    xr, xi = xf[..., 0], xf[..., 1]
    c, s = cos[None, None], sin[None, None]
    out = mx.stack([xr * c - xi * s, xr * s + xi * c], axis=-1)
    return out.reshape(B, H, L, D).astype(dt)


class Attention(nn.Module):
    def __init__(self, dim, n_heads, qk_norm=True, eps=1e-5):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.fp16_attention = False
        self.packed_qkv = False
        self.head_chunk = 0
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = [nn.Linear(dim, dim, bias=False)]
        if qk_norm:
            self.norm_q = RMSNorm(self.head_dim, eps)
            self.norm_k = RMSNorm(self.head_dim, eps)

    def _head_chunked(self,x,mask,cos,sin,Q,query):
        """Exact attention topology, bounded Q/K/V activation footprint.
        All keys remain visible; only independent heads are partitioned.
        GEMM kernel selection can differ, so numerical parity is measured.
        """
        B,L,_=x.shape
        D=self.head_dim
        # Only dense, bias-free projections are supported. Quantized or
        # scaled-FP16 projection modules must use the original path.
        if "qkv" in self:
            if not isinstance(self.qkv,nn.Linear):raise ValueError("head chunk requires dense QKV")
            qw,kw,vw=mx.split(self.qkv.weight,3,axis=0)
        else:
            if not all(isinstance(m,nn.Linear) for m in (self.to_q,self.to_k,self.to_v)):
                raise ValueError("head chunk requires dense QKV")
            qw,kw,vw=(m.weight for m in (self.to_q,self.to_k,self.to_v))
        mx.eval(x,qw,kw,vw)
        outputs=[]
        for start in range(0,self.n_heads,self.head_chunk):
            end=min(self.n_heads,start+self.head_chunk)
            n=end-start
            sl=slice(start*D,end*D)
            q=(x[:,query]@qw[sl].T).reshape(B,Q,n,D)
            k=(x@kw[sl].T).reshape(B,L,n,D)
            v=(x@vw[sl].T).reshape(B,L,n,D)
            if FUSED and "norm_q" in self and kernels.supported(q,self.norm_q.weight):
                q=kernels.qk_norm_rope(q,self.norm_q.weight,cos[query],sin[query],self.norm_q.eps)
                k=kernels.qk_norm_rope(k,self.norm_k.weight,cos,sin,self.norm_k.eps)
                v=v.transpose(0,2,1,3)
            else:
                if "norm_q" in self:q,k=self.norm_q(q),self.norm_k(k)
                q,k,v=(z.transpose(0,2,1,3) for z in (q,k,v))
                q,k=apply_rope(q,cos[query],sin[query]),apply_rope(k,cos,sin)
            m=mask
            if m is not None:
                if m.ndim>=2 and m.shape[-2]==L:m=m[...,query,:]
                if m.ndim==4 and m.shape[1]==self.n_heads:m=m[:,start:end]
            if self.fp16_attention and q.dtype==mx.bfloat16:
                o=kernels.scaled_fp16_attention(q,k,v,scale=D**-0.5,mask=m)
            else:o=mx.fast.scaled_dot_product_attention(q,k,v,scale=D**-0.5,mask=m)
            o=o.transpose(0,2,1,3).reshape(B,Q,n*D)
            mx.eval(o);outputs.append(o)
            del q,k,v,o
        return self.to_out[0](mx.concatenate(outputs,axis=-1))

    def __call__(self, x, mask, cos, sin, *, query_tokens=None, query_rows=None):
        B, L, _ = x.shape
        if query_rows is not None and (query_tokens is not None or query_rows.ndim!=1 or query_rows.dtype not in (mx.int32,mx.int64)):
            raise ValueError("expected one integer query-row vector")
        Q = len(query_rows) if query_rows is not None else L if query_tokens is None else query_tokens
        query = query_rows if query_rows is not None else slice(0,Q)
        if not 0 < Q <= L:
            raise ValueError("invalid query token count")
        if self.head_chunk and self.head_chunk<self.n_heads:
            return self._head_chunked(x,mask,cos,sin,Q,query)
        packed = (
            self.packed_qkv and FUSED and Q==L and query_rows is None and "qkv" in self
            and "norm_q" in self and self.head_dim==128
            and x.dtype==mx.bfloat16 and self.norm_q.weight.dtype==mx.bfloat16
            and self.norm_k.weight.dtype==mx.bfloat16 and self.norm_q.eps==self.norm_k.eps
        )
        if packed:
            q,k,v=kernels.packed_qkv_norm_rope(self.qkv(x),self.norm_q.weight,self.norm_k.weight,cos,sin,self.norm_q.eps,self.n_heads)
        else:
            if "qkv" in self:
                if query_rows is not None and isinstance(self.qkv,nn.Linear):
                    # Dense fused storage: skip unused Q rows, retain full K/V.
                    d=self.n_heads*self.head_dim
                    q=(x[:,query]@self.qkv.weight[:d].T).reshape(B,Q,self.n_heads,self.head_dim)
                    k,v=(t.reshape(B,L,self.n_heads,self.head_dim) for t in mx.split(x@self.qkv.weight[d:].T,2,axis=-1))
                else:
                    q,k,v=(a.reshape(B,L,self.n_heads,self.head_dim) for a in mx.split(self.qkv(x),3,axis=-1))
                    q=q[:,query]
            else:
                q = self.to_q(x[:, query]).reshape(B, Q, self.n_heads, self.head_dim)
                k = self.to_k(x).reshape(B, L, self.n_heads, self.head_dim)
                v = self.to_v(x).reshape(B, L, self.n_heads, self.head_dim)
            if FUSED and "norm_q" in self and kernels.supported(q, self.norm_q.weight):
                q = kernels.qk_norm_rope(q, self.norm_q.weight, cos[query], sin[query], self.norm_q.eps)
                k = kernels.qk_norm_rope(k, self.norm_k.weight, cos, sin, self.norm_k.eps)
                v = v.transpose(0, 2, 1, 3)
            else:
                if "norm_q" in self:
                    q = self.norm_q(q)
                    k = self.norm_k(k)
                q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
                q = apply_rope(q, cos[query], sin[query])
                k = apply_rope(k, cos, sin)
        if mask is not None and mask.ndim>=2 and mask.shape[-2]==L and (Q!=L or query_rows is not None):
            mask=mask[...,query,:]
        if self.fp16_attention and q.dtype == mx.bfloat16:
            o = kernels.scaled_fp16_attention(q,k,v,scale=self.head_dim**-0.5,mask=mask)
        else:
            o = mx.fast.scaled_dot_product_attention(q,k,v,scale=self.head_dim**-0.5,mask=mask)
        return self.to_out[0](o.transpose(0, 2, 1, 3).reshape(B, Q, -1))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.chunk_size=0
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def _compute(self, x):
        if "gate_up" in self:
            gate, up = mx.split(self.gate_up(x), 2, axis=-1)
        else:
            gate, up = self.w1(x), self.w3(x)
        return self.w2(nn.silu(gate) * up)

    def __call__(self,x):
        # FFN is tokenwise. Bound activation memory without changing attention.
        if not self.chunk_size or x.shape[1]<=self.chunk_size:
            return self._compute(x)
        mx.eval(x)
        parts=[]
        for start in range(0,x.shape[1],self.chunk_size):
            part=self._compute(x[:,start:start+self.chunk_size])
            mx.eval(part)
            parts.append(part)
        return mx.concatenate(parts,axis=1)


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, norm_eps, qk_norm, modulation=True):
        super().__init__()
        self.attention = Attention(dim, n_heads, qk_norm)
        self.feed_forward = FeedForward(dim, int(dim / 3 * 8))
        self.attention_norm1 = RMSNorm(dim, norm_eps)
        self.ffn_norm1 = RMSNorm(dim, norm_eps)
        self.attention_norm2 = RMSNorm(dim, norm_eps)
        self.ffn_norm2 = RMSNorm(dim, norm_eps)
        self.modulation = modulation
        self.fused_mod_norm = False
        if modulation:
            self.adaLN_modulation = [nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim)]

    def _mod_norm(self, norm, x, mod, residual=None):
        if (self.fused_mod_norm and x.dtype == norm.weight.dtype == mod.dtype == mx.bfloat16
            and mod.shape == (x.shape[0],1,x.shape[-1])
            and (residual is None or residual.dtype==x.dtype)):
            return kernels.modulated_rms_norm(x,norm.weight,mod,norm.eps,residual)
        y=norm(x)*mod
        return y if residual is None else residual+y

    def modulation_parameters(self, adaln):
        sm,gm,sf,gf=mx.split(self.adaLN_modulation[0](adaln)[:,None,:],4,axis=-1)
        return 1.0+sm,mx.tanh(gm),1.0+sf,mx.tanh(gf)

    def __call__(self, x, mask, cos, sin, adaln=None, *, query_tokens=None, query_rows=None, capture_components=False):
        residual=x[:,query_rows] if query_rows is not None else x if query_tokens is None else x[:,:query_tokens]
        if self.modulation:
            scale_msa,gate_msa,scale_mlp,gate_mlp=self.modulation_parameters(adaln)
            if capture_components and self.fused_mod_norm:
                raise ValueError("component capture requires unfused modulation normalization")
            a = self.attention(self._mod_norm(self.attention_norm1,x,scale_msa), mask, cos, sin, query_tokens=query_tokens,query_rows=query_rows)
            x = self._mod_norm(self.attention_norm2,a,gate_msa,residual)
            ff=self.feed_forward(self._mod_norm(self.ffn_norm1,x,scale_mlp))
            if capture_components:
                attn=self.attention_norm2(a)
                mlp=self.ffn_norm2(ff)
                return x+mlp*gate_mlp,(attn,mlp,gate_msa,gate_mlp)
            x = self._mod_norm(self.ffn_norm2,ff,gate_mlp,x)
        else:
            if capture_components:raise ValueError("component capture requires modulation")
            a = self.attention(self.attention_norm1(x), mask, cos, sin, query_tokens=query_tokens,query_rows=query_rows)
            x = residual + self.attention_norm2(a)
            x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        return x


class FinalLayer(nn.Module):
    def __init__(self, dim, out_ch):
        super().__init__()
        self.norm_final = LayerNorm(dim, eps=1e-6, affine=False)
        self.linear = nn.Linear(dim, out_ch)
        self.adaLN_modulation = [nn.SiLU(), nn.Linear(min(dim, ADALN_EMBED_DIM), dim)]

    def __call__(self, x, c):
        scale = 1.0 + self.adaLN_modulation[1](nn.silu(c))
        return self.linear(self.norm_final(x) * scale[:, None, :])


class ToClipMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 2048)
        self.layer_norm1 = LayerNorm(2048)
        self.fc2 = nn.Linear(2048, out_dim)
        self.layer_norm2 = LayerNorm(out_dim)

    def __call__(self, x):
        x = nn.relu(self.layer_norm1(self.fc1(x)))
        return self.layer_norm2(self.fc2(x))


class DiT(nn.Module):
    def __init__(self, cfg: dict, mlp_cfg: dict):
        super().__init__()
        self.cfg = cfg
        dim, n_heads, eps = cfg["dim"], cfg["n_heads"], cfg["norm_eps"]
        qk_norm = cfg.get("qk_norm", True)
        self.patch, self.fpatch = cfg["all_patch_size"][0], cfg["all_f_patch_size"][0]
        assert len(cfg["all_patch_size"]) == 1
        self.in_channels = cfg["in_channels"]
        self.t_scale = cfg.get("t_scale", 1000.0)
        self.axes_dims = cfg["axes_dims"]
        self.theta = cfg.get("rope_theta", 256.0)
        self.padding_mode = cfg.get("alignment_padding_mode")
        key = f"{self.patch}-{self.fpatch}"
        pdim = self.fpatch * self.patch * self.patch * self.in_channels
        self.all_x_embedder = {key: nn.Linear(pdim, dim)}
        self.all_final_layer = {key: FinalLayer(dim, pdim)}
        n_ref = cfg.get("n_refiner_layers", 2)
        self.noise_refiner = [TransformerBlock(dim, n_heads, eps, qk_norm, True) for _ in range(n_ref)]
        self.context_refiner = [TransformerBlock(dim, n_heads, eps, qk_norm, False) for _ in range(n_ref)]
        self.t_embedder = TimestepEmbedder(min(dim, ADALN_EMBED_DIM), 1024)
        cap_dim = cfg["cap_feat_dim"]
        self.cap_embedder = [RMSNorm(cap_dim, eps), nn.Linear(cap_dim, dim)]
        if self.padding_mode == "learned":
            self.x_pad_token = mx.zeros((1, dim))
            self.cap_pad_token = mx.zeros((1, dim))
        self.layers = [TransformerBlock(dim, n_heads, eps, qk_norm, True) for _ in range(cfg["n_layers"])]
        # condition MLP (ConditionedTransformer.mlp)
        self.use_identity_mlp = mlp_cfg.get("use_identity_mlp", False)
        self.text_encoder_norm = mlp_cfg.get("text_encoder_norm", False)
        if not self.use_identity_mlp:
            self.mlp = ToClipMLP(mlp_cfg.get("diffusion_c_input_dim", 2048), cap_dim)
        self._rope_cache = {}
        self.eval_interval = 1
        self.trim_output = False
        self.trim_last_block = False

    # ---------------------------------------------------------------- helpers
    def encode_condition(self, cond):
        """cond: [B, Lc, c_in] (connector output). Returns mlp features."""
        if self.text_encoder_norm:
            n = mx.sqrt(mx.sum(cond.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            cond = (cond / mx.maximum(n, 1e-12) * 1000.0).astype(cond.dtype)
        return cond if self.use_identity_mlp else self.mlp(cond)

    def _layout(self, H, W, cap_len, frames=1):
        """Position ids + padding in frame, height, width order."""
        key = (H, W, cap_len, frames)
        if key in self._rope_cache:
            return self._rope_cache[key]
        p = self.patch
        cap_pad = (-cap_len) % SEQ_MULTI_OF
        cap_pos = np.stack([np.arange(1, 1 + cap_len + cap_pad), np.zeros(cap_len + cap_pad), np.zeros(cap_len + cap_pad)], -1)
        Ht, Wt = H // p, W // p
        n_img = frames * Ht * Wt
        img_pad = (-n_img) % SEQ_MULTI_OF
        f0 = cap_len + cap_pad + 1
        ff, hh, ww = np.meshgrid(np.arange(f0, f0 + frames), np.arange(Ht), np.arange(Wt), indexing="ij")
        img_pos = np.stack([ff.ravel(), hh.ravel(), ww.ravel()], -1)
        if img_pad:
            img_pos = np.concatenate([img_pos, np.zeros((img_pad, 3))], 0)
        img_pos = img_pos.astype(np.int64)
        cap_pos = cap_pos.astype(np.int64)
        if self.padding_mode == "zero_masked" and DROP_PAD:
            # Pad rows are masked as keys in every layer and never reach the
            # output, so removing them is exact -- provided the image keeps its
            # padded position offset f0 (computed above). No mask => faster SDPA.
            img_pos, cap_pos = img_pos[:n_img], cap_pos[:cap_len]
            img_pad = cap_pad = 0
        xc, xs = rope_cos_sin(img_pos, self.axes_dims, self.theta)
        cc, cs = rope_cos_sin(cap_pos, self.axes_dims, self.theta)
        uc, us = mx.concatenate([xc, cc], 0), mx.concatenate([xs, cs], 0)
        out = dict(n_img=n_img, img_pad=img_pad, cap_pad=cap_pad, x=(xc, xs), cap=(cc, cs), uni=(uc, us))
        if self.padding_mode == "zero_masked" and (img_pad or cap_pad):
            # boolean key masks (True = attend); only for streams with padding
            def m(valid):
                return mx.array(valid)[None, None, None, :]
            vx = np.r_[np.ones(n_img, bool), np.zeros(img_pad, bool)]
            vc = np.r_[np.ones(cap_len, bool), np.zeros(cap_pad, bool)]
            out["mask_x"] = m(vx) if img_pad else None
            out["mask_cap"] = m(vc) if cap_pad else None
            out["mask_uni"] = m(np.r_[vx, vc])
        self._rope_cache[key] = out
        return out

    def prepare_context(self, cap_feats, cap_feats_2, H, W, total, batch=1):
        """Refined caption is independent of latents and timestep; reuse for a sampling run."""
        key = f"{self.patch}-{self.fpatch}"
        dtype = self.all_x_embedder[key].weight.dtype
        cap_len = (0 if cap_feats is None else cap_feats.shape[1]) + (0 if cap_feats_2 is None else cap_feats_2.shape[1])
        lay = self._layout(H, W, cap_len, total)
        parts = []
        if cap_feats is not None:
            parts.append(self.cap_embedder[1](self.cap_embedder[0](cap_feats.astype(dtype))))
        if cap_feats_2 is not None:
            parts.append(cap_feats_2.astype(dtype))
        c = mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        if lay["cap_pad"]:
            pad_val = self.cap_pad_token if self.padding_mode == "learned" else mx.zeros((1, c.shape[-1]), c.dtype)
            c = mx.concatenate([c, mx.broadcast_to(pad_val[None], (batch, lay["cap_pad"], c.shape[-1])).astype(c.dtype)], 1)
        return self._run_refiners(c,self.context_refiner,getattr(self,"_stream_context",None),lay.get("mask_cap"),*lay["cap"])

    @staticmethod
    def _run_refiners(x,resident,source,*args):
        layers=resident if source is None else source()
        try:
            for layer in layers:
                x=layer(x,*args);mx.eval(x)
                if source is not None:del layer
        finally:
            if source is not None:layers.close()
        return x

    # ---------------------------------------------------------------- forward
    def prepare_image(self, latents, t, cap_len, reference=None):
        """The image stream before joint attention is identical for both CFG branches."""
        single = latents.ndim == 4
        if single:
            latents = latents[:, :, None]
        B, C, F, H, W = latents.shape
        if reference is not None:
            if reference.ndim == 4:
                reference = reference[:, :, None]
            if reference.shape[:2] != (B, C) or reference.shape[-2:] != (H, W):
                raise ValueError("reference shape must match noisy latents")
            latents = mx.concatenate([latents, reference], axis=2)
        total = latents.shape[2]
        p = self.patch
        if self.fpatch != 1 or H % p or W % p:
            raise ValueError("expected fpatch=1 and spatial patch-aligned inputs")
        if total > 1 and not self.cfg.get("multi_frame_output", False):
            raise ValueError("checkpoint does not support multi-frame output")
        key = f"{p}-{self.fpatch}"
        dtype = self.all_x_embedder[key].weight.dtype
        lay = self._layout(H, W, cap_len, total)
        adaln = self.t_embedder(t * self.t_scale)
        x = latents.reshape(B, C, total, H // p, p, W // p, p).transpose(0, 2, 3, 5, 4, 6, 1)
        x = x.reshape(B, lay["n_img"], p * p * C)
        if lay["img_pad"]:
            x = mx.concatenate([x, mx.repeat(x[:, -1:], lay["img_pad"], axis=1)], 1)
        x = self.all_x_embedder[key](x.astype(dtype))
        adaln = adaln.astype(x.dtype)
        if lay["img_pad"]:
            pad_val = self.x_pad_token if self.padding_mode == "learned" else mx.zeros((1, x.shape[-1]), x.dtype)
            x = mx.concatenate([x[:, : lay["n_img"]], mx.broadcast_to(pad_val[None], (B, lay["img_pad"], x.shape[-1])).astype(x.dtype)], 1)
        mx_, mc, mu = lay.get("mask_x"), lay.get("mask_cap"), lay.get("mask_uni")
        x=self._run_refiners(x,self.noise_refiner,getattr(self,"_stream_noise",None),mx_,*lay["x"],adaln)

        return x, adaln, lay, (B,C,F,H,W,total,single,cap_len)

    @staticmethod
    def repeat_prepared_image(prepared):
        x, adaln, lay, (B,C,F,H,W,total,single,cap_len) = prepared
        return mx.concatenate([x,x],0), mx.concatenate([adaln,adaln],0), lay, (2*B,C,F,H,W,total,single,cap_len)

    def denoise_prepared(self, prepared, cap_feats, cap_feats_2=None, *, prepared_context=None, residual_cache=None, cache_force=False, cache_step=None):
        x, adaln, lay, (B,C,F,H,W,total,single,cap_len) = prepared
        p=self.patch;key=f"{p}-{self.fpatch}";mu=lay.get("mask_uni")
        c = self.prepare_context(cap_feats, cap_feats_2, H, W, total, B) if prepared_context is None else prepared_context
        if c.shape != (B, cap_len + lay["cap_pad"], x.shape[-1]) or c.dtype != x.dtype:
            raise ValueError("prepared context shape/dtype mismatch")

        u = mx.concatenate([x, c], axis=1)
        n_out=F*(H//p)*(W//p)
        cache_first=cache_after=None
        cache_hit=False
        source=getattr(self,"_stream_joint",None)
        joint_count=len(self.layers) if source is None else self._stream_joint_count
        joint=self.layers if source is None else source()
        try:
            for i,layer in enumerate(joint):
                if i==0 and residual_cache is not None and joint_count>1:
                    before=u
                    u=layer(u,mu,*lay["uni"],adaln)
                    mx.eval(u)
                    reused,cache_first=residual_cache.probe(before,u,n_out,force=cache_force,step=cache_step,frame_tokens=(H//p)*(W//p))
                    if reused is not None:
                        u=reused;cache_hit=True;break
                    cache_after=u
                    del before
                elif self.trim_last_block and i==joint_count-1:
                    u = layer(u, mu, *lay["uni"], adaln,query_tokens=n_out)
                else:
                    u = layer(u, mu, *lay["uni"], adaln)
                if source is not None or (i+1) % self.eval_interval == 0:mx.eval(u)
                if source is not None:del layer
        finally:
            if source is not None:joint.close()
        if cache_first is not None and not cache_hit:
            residual_cache.update(cache_first,cache_after,u,n_out)
        return self._finish_joint(u,prepared,cache_hit)

    def _finish_joint(self,u,prepared,cache_hit=False):
        _,adaln,_,(B,C,F,H,W,total,single,cap_len)=prepared
        p=self.patch;key=f"{p}-{self.fpatch}"
        n_out=F*(H//p)*(W//p)
        # Final projection/norm are tokenwise. No caption, alignment or
        # reference-frame rows need to enter them.
        if self.trim_output or self.trim_last_block or cache_hit:
            u = self.all_final_layer[key](u[:, :n_out], adaln).astype(mx.float32)
        else:
            u = self.all_final_layer[key](u, adaln)[:, :n_out].astype(mx.float32)
        u = u.reshape(B, F, H // p, W // p, p, p, C).transpose(0, 6, 1, 2, 4, 3, 5)
        u = u.reshape(B, C, F, H, W)
        return u[:, :, 0] if single else u

    def denoise_pair(self,prepared,positive_context,negative_context,*,residual_caches=None,cache_force=False,cache_step=None,grouped_caches=None,token_caches=None,token_store=True):
        """Independent CFG streams sharing resident or streamed weights.

        Optional branch-local residual caches can skip either or both tails.
        The first block is always evaluated, and refreshes share weights.
        """
        x,adaln,lay,(B,C,F,H,W,total,single,cap_len)=prepared
        source=getattr(self,"_stream_joint",None)
        joint_count=len(self.layers) if source is None else self._stream_joint_count
        for c in (positive_context,negative_context):
            if c.shape!=(B,cap_len+lay["cap_pad"],x.shape[-1]) or c.dtype!=x.dtype:
                raise ValueError("prepared context shape/dtype mismatch")
        branches=[mx.concatenate([x,c],axis=1) for c in (positive_context,negative_context)]
        n_frame=(H//self.patch)*(W//self.patch)
        n_out=F*n_frame
        mu=lay.get("mask_uni")
        if grouped_caches is not None:
            if source is None or token_caches is not None or residual_caches is not None or self.trim_last_block:
                raise ValueError("grouped cache requires full sequence and no tail cache")
            return self._denoise_grouped_pair(prepared,branches,grouped_caches,cache_force,cache_step)
        if token_caches is not None:
            if len(token_caches)!=2 or any(c.block_count!=joint_count for c in token_caches) or residual_caches is not None or self.trim_last_block:
                raise ValueError("token cache requires full sequence and no other cache")
            joint=iter(self.layers) if source is None else source()
            try:
                for i,layer in enumerate(joint):
                    for j,c in enumerate(token_caches):
                        branches[j]=c.run(i,layer,branches[j],mu,*lay["uni"],adaln,n_out,n_frame,cache_force,cache_step,store=token_store)
                    del layer
            finally:
                if source is not None:joint.close()
            return tuple(self._finish_joint(u,prepared) for u in branches)
        hits=[False,False]
        first=[None,None]
        after_first=[None,None]
        caches=residual_caches if residual_caches is not None else (None,None)
        if len(caches)!=2:raise ValueError("expected two CFG caches")
        joint=iter(self.layers) if source is None else source()
        try:
            for i,layer in enumerate(joint):
                kwargs={"query_tokens":n_out} if self.trim_last_block and i==joint_count-1 else {}
                for j in range(2):
                    if hits[j]:continue
                    before=branches[j]
                    branches[j]=layer(before,mu,*lay["uni"],adaln,**kwargs)
                    mx.eval(branches[j])
                    if i==0 and caches[j] is not None and joint_count>1:
                        reused,first[j]=caches[j].probe(before,branches[j],n_out,force=cache_force,step=cache_step,frame_tokens=n_frame)
                        if reused is not None:
                            branches[j]=reused;hits[j]=True
                        else:after_first[j]=branches[j]
                    del before
                del layer
                if all(hits):break
        finally:
            if source is not None:joint.close()
        for j in range(2):
            if first[j] is not None and not hits[j]:
                caches[j].update(first[j],after_first[j],branches[j],n_out)
        return tuple(self._finish_joint(u,prepared,hit) for u,hit in zip(branches,hits))

    def _denoise_grouped_pair(self,prepared,branches,caches,force,step):
        _,adaln,lay,(_,_,F,H,W,_,_,_)=prepared
        n_frame=(H//self.patch)*(W//self.patch)
        n_out=F*n_frame
        mu=lay.get("mask_uni")
        if len(caches)!=2 or any(c.block_count!=self._stream_joint_count for c in caches):
            raise ValueError("group cache mismatch")
        pending=[None,None]
        hits=[False,False]
        calls=[0,0]
        joint=self._stream_joint()
        try:
            for i,layer in enumerate(joint):
                for j,c in enumerate(caches):
                    start,end=c.range(i)
                    group=c.groups.get(start)
                    if i==start:
                        hits[j]=False
                        pending[j]=None
                    if hits[j]:
                        continue
                    before=branches[j]
                    branches[j]=layer(before,mu,*lay["uni"],adaln)
                    mx.eval(branches[j])
                    calls[j]+=1
                    if group is not None and i==start:
                        reused,first=group.probe(before,branches[j],n_out,force=force,
                            step=step,frame_tokens=n_frame,keep_all=True)
                        if reused is not None:
                            branches[j]=reused
                            hits[j]=True
                        else:
                            pending[j]=(first,branches[j])
                    if group is not None and i==end:
                        first,after=pending[j]
                        group.update(first,after,branches[j],n_out,keep_all=True)
                        pending[j]=None
                    del before
                del layer
        finally:
            joint.close()
        for c,n in zip(caches,calls):
            c.calls.append(dict(step=step,evaluated=n,skipped=c.block_count-n,forced=force))
        return tuple(self._finish_joint(u,prepared) for u in branches)

    def __call__(self, latents, t, cap_feats, cap_feats_2=None, reference=None, *, prepared_context=None):
        """Noisy latents [B,C,F,H,W]; reference frames are appended, never exported."""
        cap_len=(0 if cap_feats is None else cap_feats.shape[1])+(0 if cap_feats_2 is None else cap_feats_2.shape[1])
        return self.denoise_prepared(self.prepare_image(latents,t,cap_len,reference),cap_feats,cap_feats_2,prepared_context=prepared_context)

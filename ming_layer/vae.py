"""Qwen-Image VAE decoder in MLX (single-frame / text-to-image path only).

Upstream decodes one latent frame at a time through causal 3D convs whose
temporal padding is ``2 * pad`` zeros on the past side. For the first (and
only) frame every causal conv therefore sees zeros for all but its last
temporal tap, so it is exactly a 2D conv with ``weight[:, :, -1]``. The
``upsample3d`` resample stores "Rep" in its cache on the first frame and skips
``time_conv``, so it is identical to ``upsample2d``. convert.py performs the
weight slicing; this module only ever sees 2D kernels (NHWC layout).
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class RMSNormC(nn.Module):
    """QwenImageRMS_norm: F.normalize over channels * sqrt(C) * gamma (fp32)."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = mx.ones((dim,))
        self.scale = dim**0.5

    def __call__(self, x):
        dt = x.dtype
        xf = x.astype(mx.float32)
        n = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        xf = xf / mx.maximum(n, 1e-12)
        return xf.astype(dt) * self.scale * self.gamma.astype(dt)


class Conv(nn.Module):
    def __init__(self, cin, cout, k, stride=1, padding=0, bias=True):
        super().__init__()
        self.weight = mx.zeros((cout, k, k, cin))
        if bias:
            self.bias = mx.zeros((cout,))
        self.stride = stride
        self.padding = padding
        self.tile_rows = 0

    def __call__(self, x):
        kh=self.weight.shape[1]
        rows=(x.shape[1]+2*self.padding-kh)//self.stride+1
        if not self.tile_rows or rows<=self.tile_rows:
            y = mx.conv2d(x, self.weight, stride=self.stride, padding=self.padding)
            return y+self.bias if "bias" in self else y
        # Each tile contains the full convolution halo. Horizontal padding
        # stays in conv2d; vertical padding is applied only at true image edges.
        mx.eval(x)
        parts=[]
        for start in range(0,rows,self.tile_rows):
            end=min(rows,start+self.tile_rows)
            lo=start*self.stride-self.padding
            hi=(end-1)*self.stride-self.padding+kh
            slab=x[:,max(0,lo):min(x.shape[1],hi)]
            top=max(0,-lo);bottom=max(0,hi-x.shape[1])
            if top or bottom:slab=mx.pad(slab,[(0,0),(top,bottom),(0,0),(0,0)])
            y=mx.conv2d(slab,self.weight,stride=self.stride,padding=(0,self.padding))
            if "bias" in self:y=y+self.bias
            mx.eval(y);parts.append(y)
        return mx.concatenate(parts,axis=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = RMSNormC(cin)
        self.conv1 = Conv(cin, cout, 3, padding=1)
        self.norm2 = RMSNormC(cout)
        self.conv2 = Conv(cout, cout, 3, padding=1)
        self.has_shortcut = cin != cout
        if self.has_shortcut:
            self.conv_shortcut = Conv(cin, cout, 1)

    def __call__(self, x):
        h = self.conv_shortcut(x) if self.has_shortcut else x
        x = self.conv1(nn.silu(self.norm1(x)))
        x = self.conv2(nn.silu(self.norm2(x)))
        return x + h


class AttnBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = RMSNormC(dim)
        self.to_qkv = Conv(dim, dim * 3, 1)
        self.proj = Conv(dim, dim, 1)

    def __call__(self, x):
        b, h, w, c = x.shape
        qkv = self.to_qkv(self.norm(x)).reshape(b, 1, h * w, 3 * c)
        q, k, v = mx.split(qkv, 3, axis=-1)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=c**-0.5)
        o = o.reshape(b, h, w, c)
        return self.proj(o) + x


class Upsample(nn.Module):
    """nearest-exact x2 (== pixel repeat for integer factor 2) + 3x3 conv."""

    def __init__(self, dim):
        super().__init__()
        self.conv = Conv(dim, dim // 2, 3, padding=1)

    def __call__(self, x):
        b, h, w, c = x.shape
        x = mx.broadcast_to(x[:, :, None, :, None, :], (b, h, 2, w, 2, c)).reshape(b, 2 * h, 2 * w, c)
        return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, cin, cout, num_res_blocks, upsample):
        super().__init__()
        self.resnets = []
        self.eval_resnets = False
        cur = cin
        for _ in range(num_res_blocks + 1):
            self.resnets.append(ResBlock(cur, cout))
            cur = cout
        self.upsampler = Upsample(cout) if upsample else None

    def __call__(self, x):
        for r in self.resnets:
            x = r(x)
            if self.eval_resnets:mx.eval(x)
        if self.upsampler is not None:
            x = self.upsampler(x)
        return x


class Decoder(nn.Module):
    def __init__(self, base_dim=96, z_dim=16, dim_mult=(1, 2, 4, 4), num_res_blocks=2, out_ch=3):
        super().__init__()
        dims = [base_dim * u for u in [dim_mult[-1]] + list(dim_mult[::-1])]
        self.conv_in = Conv(z_dim, dims[0], 3, padding=1)
        self.mid_res0 = ResBlock(dims[0], dims[0])
        self.mid_attn = AttnBlock(dims[0])
        self.mid_res1 = ResBlock(dims[0], dims[0])
        self.up_blocks = []
        for i, (cin, cout) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0:
                cin = cin // 2
            self.up_blocks.append(UpBlock(cin, cout, num_res_blocks, i != len(dim_mult) - 1))
        self.norm_out = RMSNormC(cout)
        self.conv_out = Conv(cout, out_ch, 3, padding=1)

    def __call__(self, x):
        x = self.conv_in(x)
        x = self.mid_res1(self.mid_attn(self.mid_res0(x)))
        for ub in self.up_blocks:
            x = ub(x)
            mx.eval(x)  # bound peak memory at 2048^2 (activations are large)
        return self.conv_out(nn.silu(self.norm_out(x)))


class VAEDecoder(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.z_dim = config["z_dim"]
        self.post_quant_conv = Conv(self.z_dim, self.z_dim, 1)
        self.decoder = Decoder(
            base_dim=config["base_dim"],
            z_dim=self.z_dim,
            dim_mult=tuple(config["dim_mult"]),
            num_res_blocks=config["num_res_blocks"],
            out_ch=config.get("input_channels", 3),
        )

    def decode(self, z_nhwc):
        """z: [B, H, W, C] VAE-space latents (already un-scaled). Returns [-1,1] NHWC."""
        x = self.post_quant_conv(z_nhwc)
        return mx.clip(self.decoder(x), -1.0, 1.0)


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = Conv(dim, dim, 3, stride=2)

    def __call__(self, x):
        return self.conv(mx.pad(x, [(0,0),(0,1),(0,1),(0,0)]))


class Encoder(nn.Module):
    """Exact single-frame spatial path; temporal downsampling bypassed on first frame."""
    def __init__(self, config):
        super().__init__()
        base=config["base_dim"]
        dims=[base]+[base*d for d in config["dim_mult"]]
        self.conv_in=Conv(config["input_channels"],base,3,padding=1)
        self.down_blocks=[]
        for i,(cin,cout) in enumerate(zip(dims[:-1],dims[1:])):
            for _ in range(config["num_res_blocks"]):
                self.down_blocks.append(ResBlock(cin,cout))
                cin=cout
            if i<len(dims)-2:
                self.down_blocks.append(Downsample(cout))
        self.mid_res0=ResBlock(dims[-1],dims[-1])
        self.mid_attn=AttnBlock(dims[-1])
        self.mid_res1=ResBlock(dims[-1],dims[-1])
        self.norm_out=RMSNormC(dims[-1])
        self.conv_out=Conv(dims[-1],config["z_dim"]*2,3,padding=1)

    def __call__(self,x):
        x=self.conv_in(x)
        for block in self.down_blocks:
            x=block(x)
            mx.eval(x)
        return self.conv_out(nn.silu(self.norm_out(self.mid_res1(self.mid_attn(self.mid_res0(x))))))


class LayerVAE(VAEDecoder):
    def __init__(self,config):
        super().__init__(config)
        self.encoder=Encoder(config)
        self.quant_conv=Conv(2*self.z_dim,2*self.z_dim,1)
        self.scale=config["scaling_factor"]
        self.shift=config["shift_factor"]

    def encode(self,x):
        """RGBA NHWC in [-1,1] -> scaled BCHW latent mode."""
        mu,_=mx.split(self.quant_conv(self.encoder(x)),2,axis=-1)
        return ((mu-self.shift)*self.scale).transpose(0,3,1,2)

    def decode_latent(self,z):
        return self.decode((z/self.scale+self.shift).transpose(0,2,3,1))

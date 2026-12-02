"""Bit-compatible re-implementation of ``torch.randn`` on the CPU generator.

Upstream seeds with ``torch.manual_seed(seed)`` and diffusers' randn_tensor
draws the initial latents on CPU, so CUDA, MPS and this MLX port can share a
seed only if we reproduce torch's CPU normal sampler:

* mt19937 seeded with init_genrand(seed) (== numpy's legacy seeding)
* float uniforms: (u32 & 0xFFFFFF) * 2**-24
* for float32 tensors with numel >= 16: ``normal_fill`` -- fill with uniforms,
  then Box-Muller on blocks of 16 (pairs j, j+8); a ragged tail re-draws the
  last 16 values.
"""
from __future__ import annotations

import numpy as np


def _uniform24(bitgen: np.random.MT19937, n: int) -> np.ndarray:
    raw = bitgen.random_raw(n).astype(np.uint32)
    return (raw & np.uint32(0xFFFFFF)).astype(np.float32) * np.float32(2.0**-24)


def _box_muller16(u: np.ndarray) -> np.ndarray:
    u = u.reshape(-1, 16)
    u1 = np.float32(1.0) - u[:, :8]
    u2 = u[:, 8:]
    radius = np.sqrt(np.float32(-2.0) * np.log(u1, dtype=np.float32), dtype=np.float32)
    theta = np.float32(2.0 * np.pi) * u2
    out = np.empty_like(u)
    out[:, :8] = radius * np.cos(theta, dtype=np.float32)
    out[:, 8:] = radius * np.sin(theta, dtype=np.float32)
    return out.reshape(-1)


def randn(shape, seed: int) -> np.ndarray:
    n = int(np.prod(shape))
    if n < 16:
        raise NotImplementedError("scalar normal path not needed for latents")
    # torch's CPU mt19937 uses the low 32 bits of the seed with init_genrand,
    # which is exactly numpy's legacy RandomState seeding (public API below).
    bg = np.random.MT19937()
    bg.state = np.random.RandomState(seed & 0xFFFFFFFF).get_state(legacy=False)
    data = _uniform24(bg, n)
    full = (n // 16) * 16
    out = np.empty(n, np.float32)
    out[:full] = _box_muller16(data[:full])
    if n % 16:
        tail = _uniform24(bg, 16)
        out[n - 16:] = _box_muller16(tail)
    return out.reshape(shape)

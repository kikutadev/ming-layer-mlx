"""FlowMatch Euler schedule exactly as the upstream pipeline drives diffusers.

What upstream *actually* runs (verified against the PyTorch dumps):

* generator.py does ``scheduler.config['use_dynamic_shifting'] = True`` after
  construction. diffusers' FrozenDict.__setitem__ only updates the dict item;
  ``set_timesteps`` reads the *attribute* ``config.use_dynamic_shifting``,
  which stays False. So the ``mu`` computed in pipeline.py (and its
  per-resolution max_shift overrides) is ignored and the static
  ``shift`` from scheduler_config.json (6.0) is applied at every resolution.
* pipeline.py sets ``scheduler.sigma_min = 0.0`` so the linspace ends at 0.

Everything is numpy float64 -> float32, mirroring diffusers' dtype path so
timesteps/sigmas match bit-for-bit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


class FlowMatchEuler:
    def __init__(self, config: dict):
        self.config = dict(config)
        n = self.config.get("num_train_timesteps", 1000)
        self.num_train_timesteps = n
        # __init__-time sigma_max (dynamic shifting was False at construction
        # time iff the json says so; shift is applied then).
        ts = np.linspace(1, n, n, dtype=np.float32)[::-1].copy()
        sig = (ts / n).astype(np.float32)
        if not self.config.get("use_dynamic_shifting", False):
            s = self.config.get("shift", 1.0)
            sig = (s * sig / (1 + (s - 1) * sig)).astype(np.float32)
        self.sigma_max = float(sig[0])
        # the attribute diffusers reads; upstream's post-hoc override is a no-op
        self.dynamic_shifting = bool(self.config.get("use_dynamic_shifting", False))
        self.sigma_min = 0.0  # pipeline override
        for key in ("shift_terminal", "use_karras_sigmas", "use_exponential_sigmas", "use_beta_sigmas",
                    "invert_sigmas", "stochastic_sampling"):
            if self.config.get(key):
                raise NotImplementedError(f"scheduler option {key} is not used by Ming-Image")
        if self.config.get("time_shift_type", "exponential") != "exponential":
            raise NotImplementedError("only exponential time shift is used upstream")

    @classmethod
    def from_dir(cls, path):
        p = Path(path)
        if p.is_dir():
            p = p / "scheduler_config.json"
        return cls(json.loads(p.read_text()))

    def mu_for(self, image_seq_len: int) -> float:
        cfg = self.config
        if image_seq_len >= 4096:
            max_seq, max_shift = image_seq_len, 1.35
        else:
            max_seq, max_shift = 4096, 1.15
        return calculate_shift(image_seq_len, cfg.get("base_image_seq_len", 256), max_seq,
                               cfg.get("base_shift", 0.5), max_shift)

    def schedule(self, num_steps: int, image_seq_len: int):
        """Returns (timesteps[float32, N], sigmas[float32, N+1])."""
        n = self.num_train_timesteps
        t = np.linspace(self.sigma_max * n, self.sigma_min * n, num_steps)
        s = t / n
        if self.dynamic_shifting:  # not reached with the shipped checkpoint (see module doc)
            mu = self.mu_for(image_seq_len)
            with np.errstate(divide="ignore"):
                s = math.exp(mu) / (math.exp(mu) + (1 / s - 1) ** 1.0)
        else:
            sh = self.config.get("shift", 1.0)
            s = sh * s / (1 + (sh - 1) * s)
        s = s.astype(np.float32)
        timesteps = (s * np.float32(n)).astype(np.float32)
        sigmas = np.concatenate([s, np.zeros(1, np.float32)])
        return timesteps, sigmas

"""Quantize a converted MLX checkpoint.

    python -m ming_mlx.quantize --src weights_mlx --dst weights_mlx_q8 \
        --llm-bits 8 --dit-bits 8 [--group-size 64]

Quantized (affine, mx.quantize):
  llm: attention qkv/dense, dense MLP, shared experts, routed experts (SwitchGLU)
  dit: attention to_q/k/v/out and feed_forward w1/w2/w3 in every block
Kept in bf16: VAE, all norms, embeddings (word_embeddings,
x/cap embedders, pad tokens), routers, timestep embedder, adaLN modulation,
final layer, and the connector/projections.
"""
from __future__ import annotations

import re

import mlx.core as mx
import mlx.nn as nn

LLM_PATTERNS = [r"\.attention\.(query_key_value|dense)$", r"\.mlp\.(gate_proj|up_proj|down_proj)$",
                r"\.shared_experts\.(gate_proj|up_proj|down_proj)$", r"\.switch_mlp\.(gate_proj|up_proj|down_proj)$"]
DIT_PATTERNS = [r"\.attention\.(to_q|to_k|to_v|qkv)$", r"\.attention\.to_out\.0$", r"\.feed_forward\.(w1|w2|w3|gate_up)$"]


def _predicate(name):
    pats = LLM_PATTERNS if name == "llm" else DIT_PATTERNS

    def pred(path, module):
        return hasattr(module, "to_quantized") and any(re.search(p, path) for p in pats)

    return pred


def quantize_module(module: nn.Module, name: str, bits: int, group_size: int = 64):
    nn.quantize(module, group_size=group_size, bits=bits, class_predicate=_predicate(name))
    return module


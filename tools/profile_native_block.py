"""Measure actual high-resolution Ming attention/FFN stage costs on one real block.

Synchronized stage timings are diagnostic, not end-to-end latency.
"""
import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx

from ming_layer.dit import TransformerBlock
from ming_layer.optimization import fuse_block
from ming_layer.pipeline import config
from tools.bench_interactive_budget import capture


def profile(block, x, mask, cos, sin, ad):
    times = {}
    def stage(name, fn):
        start = time.perf_counter()
        out = fn()
        mx.eval(out)
        times[name] = time.perf_counter() - start
        return out
    sm, gm, sf, gf = stage("modulation", lambda: block.modulation_parameters(ad))
    a_in = stage("attention_input_norm", lambda: block._mod_norm(block.attention_norm1, x, sm))
    a = stage("attention", lambda: block.attention(a_in, mask, cos, sin))
    h = stage("attention_residual", lambda: block._mod_norm(block.attention_norm2, a, gm, x))
    f_in = stage("ffn_input_norm", lambda: block._mod_norm(block.ffn_norm1, h, sf))
    f = stage("ffn", lambda: block.feed_forward(f_in))
    out = stage("ffn_residual", lambda: block._mod_norm(block.ffn_norm2, f, gf, h))
    return out, times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if args.out.exists() or args.repeats < 1:
        raise ValueError("invalid output or repeats")
    mx.set_cache_limit(512 << 20)
    x, ad, cos, sin, mask, weights = capture(args.source, args.run)
    cfg = config("transformer/config.json")
    report = {"scope": "Actual initial positive joint block; warmed resident block; explicit stage synchronization. Not full-generation latency or quality parity.",
              "shape": list(x.shape), "modes": {}}
    reference = None
    for name, heads, chunk, fused, norm in [
        ("stream_style", 10, 2048, False, False),
        ("wide_fused", 0, 0, True, False),
        ("wide_fused_mod_norm", 0, 0, True, True),
    ]:
        b = TransformerBlock(cfg["dim"], cfg["n_heads"], cfg["norm_eps"], cfg["qk_norm"])
        b.load_weights(list(weights.items()), strict=True)
        if fused:
            fuse_block(b)
        b.attention.packed_qkv = fused
        b.attention.head_chunk = heads
        b.feed_forward.chunk_size = chunk
        b.fused_mod_norm = norm
        mx.eval(b.parameters())
        y = b(x, mask, cos, sin, ad)
        mx.eval(y)
        if reference is None:
            reference = y
        exact = bool(mx.array_equal(reference, y).item())
        err = y.astype(mx.float32) - reference.astype(mx.float32)
        rmse = float((mx.sqrt(mx.mean(err*err)) / mx.maximum(mx.sqrt(mx.mean(reference.astype(mx.float32)**2)), 1e-12)).item())
        del err
        stages, wall = [], []
        mx.reset_peak_memory()
        for _ in range(args.repeats):
            t = time.perf_counter()
            z = b(x, mask, cos, sin, ad)
            mx.eval(z)
            wall.append(time.perf_counter()-t)
            del z
            z, timing = profile(b, x, mask, cos, sin, ad)
            assert bool(mx.array_equal(z, y).item()), "profile must reproduce uninstrumented block"
            stages.append(timing)
            del z
        row = {"exact": exact, "relative_rmse": rmse, "wall_median_s": statistics.median(wall),
               "wall_samples_s": wall, "stage_median_s": {k: statistics.median(s[k] for s in stages) for k in stages[0]},
               "stage_samples_s": stages, "peak_gib": mx.get_peak_memory()/2**30}
        report["modes"][name] = row
        print(name, row, flush=True)
        args.out.write_text(json.dumps(report, indent=2)+"\n")
        del b, y
        gc.collect()
        mx.clear_cache()
    report["complete"] = True
    args.out.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()

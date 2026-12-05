"""Matched native-resolution block benchmark against the unmodified vanch007 port.

No extra checkpoint download. Both blocks receive the same real activation,
RoPE, timestep modulation and BF16 weights. Not end-to-end parity or speed.
"""
import argparse
import gc
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from ming_layer.dit import TransformerBlock
from ming_layer.optimization import fuse_block
from ming_layer.pipeline import config
from tools.bench_interactive_budget import capture


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--competitor", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--only", choices=["vanch007_fast", "vanch007_default", "ours_wide_fused", "ours_stream_style"])
    a = p.parse_args()
    if a.out.exists() or a.repeats < 1:
        raise ValueError("invalid report destination or repeat count")
    repo = a.competitor.resolve()
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip():
        raise ValueError("competitor checkout must be unmodified")
    sys.path.insert(0, str(repo))
    from mlx_ming_image_layer import dit as other
    mx.set_cache_limit(512 << 20)
    x, ad, cos, sin, mask, weights = capture(a.source, a.run)
    if mask is not None:
        raise ValueError("competitor does not expose an attention mask; cannot compare this input")
    cfg = config("transformer/config.json")
    other_cfg = other.DiTConfig.from_json(Path("configs/transformer/config.json"))
    report = {"scope": __doc__, "competitor_revision": revision,
              "mlx_version": mx.__version__, "device": mx.device_info()["device_name"],
              "shape": list(x.shape), "source_run": a.run.name, "modes": {}}
    reference = None
    for name, is_other, fast, heads, chunk in [
        ("ours_stream_style", False, False, 10, 2048),
        ("ours_wide_fused", False, True, 0, 0),
        ("vanch007_default", True, False, 0, 0),
        ("vanch007_fast", True, True, 0, 0),
    ]:
        if a.only and name not in ("ours_stream_style", a.only):
            continue
        if is_other:
            other.set_fast_paths(fast)
            other.set_compiled_rope(fast)
            block = other.TransformerBlock(other_cfg, True)
            block.load_weights(list(weights.items()), strict=True)
            call = lambda: block(x, cos, sin, ad)
        else:
            block = TransformerBlock(cfg["dim"], cfg["n_heads"], cfg["norm_eps"], cfg["qk_norm"])
            block.load_weights(list(weights.items()), strict=True)
            if fast:
                fuse_block(block)
                block.attention.packed_qkv = True
            block.attention.head_chunk = heads
            block.feed_forward.chunk_size = chunk
            call = lambda: block(x, mask, cos, sin, ad)
        mx.eval(block.parameters())
        y = call()
        mx.eval(y)
        if reference is None:
            reference = y
        diff = y.astype(mx.float32) - reference.astype(mx.float32)
        finite = bool(mx.all(mx.isfinite(y)).item())
        if not finite:
            raise ValueError(f"non-finite output: {name}")
        exact = bool(mx.array_equal(y, reference).item())
        rmse = float((mx.sqrt(mx.mean(diff*diff))/mx.maximum(mx.sqrt(mx.mean(reference.astype(mx.float32)**2)), 1e-12)).item())
        del diff, y
        mx.reset_peak_memory()
        samples = []
        for _ in range(a.repeats):
            t = time.perf_counter()
            y = call()
            mx.eval(y)
            samples.append(time.perf_counter()-t)
            del y
        row = dict(exact=exact, relative_rmse=rmse, seconds=samples,
                   median_s=statistics.median(samples), peak_gib=mx.get_peak_memory()/2**30)
        report["modes"][name] = row
        print(name, row, flush=True)
        a.out.write_text(json.dumps(report, indent=2)+"\n")
        del call, block
        gc.collect()
        mx.clear_cache()
    report["complete"] = a.only is None
    report["selected_mode"] = a.only
    a.out.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()

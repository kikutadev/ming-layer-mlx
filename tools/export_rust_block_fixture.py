"""Export actual first-block activations for Rust/Python parity only."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from ming_layer.dit import TransformerBlock
from ming_layer.pipeline import config
from tools.bench_interactive_budget import capture

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
p.add_argument("run", type=Path)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
if a.out.exists():
    raise FileExistsError(a.out)
mx.set_cache_limit(512 << 20)
x, ad, cos, sin, mask, weights = capture(a.source, a.run)
if mask is not None:
    raise ValueError("Rust joint path requires learned, unmasked padding")
cfg = config("transformer/config.json")
block = TransformerBlock(cfg["dim"], cfg["n_heads"], cfg["norm_eps"], cfg["qk_norm"])
block.load_weights(list(weights.items()), strict=True)
block.attention.head_chunk = 10
block.feed_forward.chunk_size = 2048
mx.eval(block.parameters(), x, ad, cos, sin)
y = block(x, mask, cos, sin, ad)
mx.eval(y)
times = []
mx.reset_peak_memory()
for _ in range(2):
    t = time.perf_counter()
    z = block(x, mask, cos, sin, ad)
    mx.eval(z)
    times.append(time.perf_counter() - t)
    del z
peak = mx.get_peak_memory()
a.out.mkdir()
mx.save_safetensors(str(a.out / "input.safetensors"), {"x": x, "ad": ad, "cos": cos, "sin": sin})
mx.save_safetensors(str(a.out / "reference.safetensors"), {"y": y})
report = {"scope": "Actual first positive joint block, prepared inputs; not end-to-end.",
          "source_run": a.run.name, "shape": list(x.shape), "mlx": mx.__version__,
          "samples_s": times, "median_s": sum(times)/len(times), "peak_bytes": peak}
(a.out / "python.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)

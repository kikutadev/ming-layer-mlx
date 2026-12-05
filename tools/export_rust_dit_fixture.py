"""Prepare real conditioning/noise and an optional Python first-update oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from PIL import Image
from ming_layer.pipeline import config, load_dit, reference_latent
from ming_layer.sampling import sample
from ming_layer.torch_rng import randn

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
p.add_argument("run", type=Path)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--oracle", action="store_true")
a = p.parse_args()
if a.out.exists():
    raise FileExistsError(a.out)
r = json.loads((a.run / "result.json").read_text())
if hashlib.sha256(a.source.read_bytes()).hexdigest() != r["input_sha256"]:
    raise ValueError("source hash mismatch")
if r["steps"] != 12 or r["cfg"] != 2.0:
    raise ValueError("expected standard schedule")
mx.set_cache_limit(512 << 20)
ref = reference_latent(Image.open(a.source), tuple(r["bucket"]))
_, c, h, w = ref.shape
noise = mx.array(randn((r["num_layers"] + 1, c, h, w), r["seed"]).transpose(1,0,2,3)[None])
cond = mx.load(str(a.run / "conditions.safetensors"))
mx.eval(ref, noise, cond["cond"], cond["cond2"])
a.out.mkdir()
mx.save_safetensors(str(a.out / "input.safetensors"),
                    {"reference": ref, "noise": noise, "cond": cond["cond"], "cond2": cond["cond2"]})
report = {"source_sha256": r["input_sha256"], "run": a.run.name, "bucket": r["bucket"],
          "layers": r["num_layers"], "steps": r["steps"], "seed": r["seed"], "cfg": r["cfg"],
          "mlx_version": mx.__version__}
if a.oracle:
    class Done(Exception):
        pass
    def capture(i, lat):
        mx.eval(lat)
        report["first_update_s"] = time.perf_counter() - start
        report["peak_bytes"] = mx.get_peak_memory()
        mx.save_safetensors(str(a.out / "reference.safetensors"), {"latent": lat})
        raise Done()
    model = load_dit(fused=True, packed_qkv=True)
    mx.reset_peak_memory()
    start = time.perf_counter()
    try:
        sample(model, config("scheduler/scheduler_config.json"), ref, cond["cond"], cond["cond2"],
               num_layers=r["num_layers"], steps=r["steps"], cfg=r["cfg"], seed=r["seed"],
               callback=capture, cfg_batch=True)
    except Done:
        pass
(a.out / "python.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report), flush=True)

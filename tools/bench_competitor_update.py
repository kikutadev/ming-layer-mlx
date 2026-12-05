"""Compare a complete first CFG update using shared real BF16 inputs and weights.

The 12-step schedule is retained, but execution stops after its first update.
This isolates the full DiT and sampling implementation, not conditioning, VAE,
or final image quality. Run each implementation in a separate process.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from PIL import Image

from ming_layer.pipeline import config, load_dit, reference_latent, studio_to_official
from ming_layer.sampling import sample
from ming_layer.scheduler import FlowMatchEuler
from ming_layer.torch_rng import randn


class FirstUpdateDone(Exception):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--competitor", type=Path, required=True)
    p.add_argument("--mode", choices=["ours", "ours_resident", "vanch007"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    r = json.loads((a.run / "result.json").read_text())
    if hashlib.sha256(a.source.read_bytes()).hexdigest() != r["input_sha256"]:
        raise ValueError("source hash mismatch")
    if r["steps"] != 12 or r["cfg"] != 2.0:
        raise ValueError("expected the standard reference schedule")
    repo = a.competitor.resolve()
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip():
        raise ValueError("competitor checkout modified")
    sys.path.insert(0, str(repo))
    from mlx_ming_image_layer import dit as other
    from mlx_ming_image_layer.sampling import denoise
    from mlx_ming_image_layer.scheduler import flow_match_schedule

    mx.set_cache_limit(512 << 20)
    ref = reference_latent(Image.open(a.source), tuple(r["bucket"]))
    _, c, h, w = ref.shape
    cond = mx.load(str(a.run / "conditions.safetensors"))
    mx.eval(ref, *cond.values())
    cfg = config("scheduler/scheduler_config.json")
    ts, sig = FlowMatchEuler(cfg).schedule(r["steps"], (h//2)*(w//2))
    sched = flow_match_schedule(r["steps"], shift=cfg["shift"], num_train_timesteps=cfg["num_train_timesteps"])
    if not np.allclose(ts, sched.timesteps, atol=0.001, rtol=0) or not np.allclose(sig, sched.sigmas, atol=1e-6, rtol=0):
        raise ValueError("sampling schedule differs")
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    start = time.perf_counter()
    if a.mode == "ours":
        model = load_dit(stream_dit=True, stream_refiners=True, ffn_chunk=2048, head_chunk=10)
    elif a.mode == "ours_resident":
        model = load_dit(fused=True, packed_qkv=True)
    else:
        model = other.DiffusionTransformer(other.DiTConfig.from_json(Path("configs/transformer/config.json")))
        raw = mx.load("weights/dit/ming_image_0.2_design_layer_bf16.safetensors")
        weights = studio_to_official(raw)
        model.load_weights(list(weights.items()), strict=True)
        del raw, weights
        mx.eval(model.parameters())
        gc.collect()
        mx.clear_cache()
    load_s = time.perf_counter()-start
    load_peak = mx.get_peak_memory()/2**30
    resident = mx.get_active_memory()/2**30
    result = None

    def capture_update(i, lat):
        nonlocal result
        mx.eval(lat)
        result = lat
        raise FirstUpdateDone()

    mx.reset_peak_memory()
    start = time.perf_counter()
    try:
        if a.mode in ("ours", "ours_resident"):
            sample(model, cfg, ref, cond["cond"], cond["cond2"], num_layers=r["num_layers"],
                   steps=r["steps"], cfg=r["cfg"], seed=r["seed"], cfg_batch=a.mode == "ours_resident", callback=capture_update)
        else:
            noise = mx.array(randn((r["num_layers"]+1,c,h,w), r["seed"]).transpose(1,0,2,3))
            denoise(model, noise, sched, cond["cond"][0], cond["cond2"][0], ref[0,:,None],
                    guidance_scale=r["cfg"], batch_cfg=True, callback=capture_update)
    except FirstUpdateDone:
        pass
    elapsed = time.perf_counter()-start
    peak = mx.get_peak_memory()/2**30
    if result is None:
        raise RuntimeError("no update captured")
    if result.ndim == 4:
        result = result[None]
    if not bool(mx.all(mx.isfinite(result)).item()):
        raise RuntimeError("nonfinite update")
    a.out.mkdir(parents=True, exist_ok=False)
    mx.save_safetensors(str(a.out/"latent.safetensors"), {"latent":result})
    report = {"scope":__doc__, "mode":a.mode,"competitor_revision":rev,
              "source_sha256":r["input_sha256"],"source_run":a.run.name,
              "bucket":r["bucket"],"layers":r["num_layers"],"steps":r["steps"],
              "seed":r["seed"],"cfg":r["cfg"],"sigma_0":float(sig[0]),"sigma_1":float(sig[1]),
              "weight_load_s":load_s,"weight_load_peak_gib":load_peak,
              "resident_gib":resident,"first_update_s":elapsed,"first_update_peak_gib":peak,
              "latent_shape":list(result.shape)}
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()

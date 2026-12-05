"""Compare native first-update stage tensors against the Python BF16 graph.

The trace is diagnostic: disk writes and synchronization invalidate timing comparisons.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx

from ming_layer.pipeline import load_dit, config
from ming_layer.scheduler import FlowMatchEuler


def compare(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"tensor shape/dtype mismatch: {a.shape} {b.shape}")
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    d = a - b
    return {
        "shape": list(a.shape),
        "exact": bool(mx.array_equal(a, b).item()),
        "relative_rmse": float((mx.sqrt(mx.mean(d*d))/mx.maximum(mx.sqrt(mx.mean(a*a)), 1e-12)).item()),
        "mae": float(mx.mean(mx.abs(d)).item()),
        "max_abs": float(mx.max(mx.abs(d)).item()),
        "finite": bool(mx.all(mx.isfinite(b)).item()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("native_latent", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    mx.set_cache_limit(512 << 20)
    f = mx.load(str(a.fixture))
    noise, ref, cond, cond2 = (f[k] for k in ("noise", "reference", "cond", "cond2"))
    model = load_dit(fused=True, packed_qkv=True)
    b, c, frames, h, w = noise.shape
    ts, sigmas = FlowMatchEuler(config("scheduler/scheduler_config.json")).schedule(12, (h//2)*(w//2))
    report = {}
    def check(name, y):
        mx.eval(y)
        r = mx.load(str(a.trace / (name+".safetensors")))[name]
        report[name] = compare(y, r)
        print(name, json.dumps(report[name]), flush=True)
    pos, neg = model.encode_condition(cond), model.encode_condition(mx.zeros_like(cond))
    neg2 = mx.zeros_like(cond2)
    cap_len = pos.shape[1]+cond2.shape[1]
    layout = model._layout(h,w,cap_len,frames+1)
    check("joint_cos", layout["uni"][0])
    check("joint_sin", layout["uni"][1])
    ctx_pos = model.prepare_context(pos,cond2,h,w,frames+1)
    ctx_neg = model.prepare_context(neg,neg2,h,w,frames+1)
    check("ctx_pos",ctx_pos)
    check("ctx_neg",ctx_neg)
    t = mx.array([(1000-float(ts[0]))/1000],dtype=mx.float32)
    prepared = model.prepare_image(noise.astype(mx.bfloat16),t,cap_len,ref.astype(mx.bfloat16))
    image, ad = prepared[:2]
    check("adaln",ad)
    check("image",image)
    prepared = model.repeat_prepared_image(prepared)
    image, ad = prepared[:2]
    u = mx.concatenate([image, mx.concatenate([ctx_pos,ctx_neg],axis=0)],axis=1)
    for i, block in enumerate(model.layers):
        u = block(u,layout.get("mask_uni"),*layout["uni"],ad)
        mx.eval(u)
        if i in (0,len(model.layers)-1):
            check("joint_first" if i==0 else "joint_last",u)
    out = model._finish_joint(u,prepared)
    positive,negative = out[:1],out[1:]
    check("positive",positive)
    check("negative",negative)
    expected = noise - float(sigmas[1]-sigmas[0])*(positive+2.0*(positive-negative))
    report["latent"] = compare(expected,mx.load(str(a.native_latent))["latent"])
    print("latent",json.dumps(report["latent"]),flush=True)
    a.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()

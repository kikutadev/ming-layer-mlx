"""Measure independently completed Python/Rust PNG-to-layer runs.

Run the two commands sequentially on one Mac and preserve /usr/bin/time -l
stderr as python.time and rust.time alongside the result folders.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from importlib.metadata import distribution

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw
from layer_occlusion import layer_occlusion


def errors(a, b):
    a = a.astype(np.float64)
    d = a - b.astype(np.float64)
    mae = float(np.abs(d).mean())
    mse = float(np.mean(d*d))
    return dict(exact=bool(np.all(d == 0)), mae=mae, rmse=mse**.5,
                max_abs=float(np.abs(d).max()),
                relative_rmse=mse**.5/max(1e-12,float(np.sqrt(np.mean(a*a)))))


def pixels(path):
    return np.asarray(Image.open(path).convert("RGBA"))


def over(a, color):
    bg = Image.new("RGBA", (a.shape[1], a.shape[0]), (color,color,color,255))
    return np.asarray(Image.alpha_composite(bg, Image.fromarray(a)).convert("RGB"))


def alpha_detail(a, b):
    """Reference-relative fractional alpha and boundary errors, at native size."""
    x, y = a[..., 3].astype(np.float32), b[..., 3].astype(np.float32)
    union = float(np.maximum(x, y).sum(dtype=np.float64))
    soft_iou = float(np.minimum(x, y).sum(dtype=np.float64) / union) if union else 1.
    fractional = ((x > 0) & (x < 255)) | ((y > 0) & (y < 255))
    # Include hard edges as well as fractional alpha; no rescaling of masks.
    def edges(z):
        out = np.zeros(z.shape, dtype=bool)
        dy = z[1:] != z[:-1]
        dx = z[:, 1:] != z[:, :-1]
        out[1:] |= dy
        out[:-1] |= dy
        out[:, 1:] |= dx
        out[:, :-1] |= dx
        return out
    boundary = edges(x) | edges(y)
    return {
        "soft_alpha_iou": soft_iou,
        "fractional_alpha_pixels": int(fractional.sum()),
        "fractional_alpha_mae": float(np.abs(x[fractional]-y[fractional]).mean()) if fractional.any() else None,
        "boundary_pixels": int(boundary.sum()),
        "boundary_alpha_mae": float(np.abs(x[boundary]-y[boundary]).mean()) if boundary.any() else None,
    }


def os_measure(path):
    t=path.read_text()
    m=re.search(r"([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys",t)
    if not m:
        raise ValueError(f"incomplete time result: {path}")
    r=dict(wall_s=float(m[1]),cpu_user_s=float(m[2]),cpu_system_s=float(m[3]))
    for key,label in [("peak_footprint_bytes","peak memory footprint"),("max_rss_bytes","maximum resident set size"),("page_faults","page faults"),("swaps","swaps")]:
        r[key]=int(re.search(r"(\d+)\s+"+label,t)[1])
    return r


def runtime_packages():
    names=["mlx","mlx-metal","numpy","Pillow","tokenizers"]
    result={}
    for name in names:
        d=distribution(name)
        files={Path(d.locate_file(f)).resolve() for f in d.files or []}
        result[name]={"version":d.version,"bytes":sum(f.stat().st_size for f in files if f.is_file())}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for name in ["python","rust"]:
        if (a.run/(name+".exit")).read_text().strip()!="0":
            raise ValueError(f"{name} did not complete")
    py=json.loads((a.run/"python/result.json").read_text())
    rs=json.loads((a.run/"rust/result.json").read_text())
    assert py["stage"]=="generated_pending_visual_qa" and rs["mode"]=="full"
    assert py["bucket"]==rs["bucket"] and py["num_layers"]==rs["layers"]
    assert all(py[k]==rs[k] for k in ["steps","seed","cfg"])
    assert hashlib.sha256(a.source.read_bytes()).hexdigest()==py["input_sha256"]
    assert py["prompt"]==(a.run/"prompt.txt").read_text()
    assert py["optimization"]["stream_dit"] and py["optimization"]["stream_refiners"]
    assert py["optimization"]["cfg_batch"] and py["optimization"]["packed_qkv"]
    assert py["optimization"]["fused_projections"] and rs["streamed"] and rs["batch_cfg"]
    assert py["optimization"]["head_chunk"] == py["optimization"]["ffn_chunk"] == 0
    assert py["optimization"]["cfg_reuse"]==1 and py["optimization"]["block_cache_threshold"]==0
    assert py["sampling_stats"]["model_steps"]==list(range(1,py["steps"]))
    assert py["sampling_stats"]["skipped_zero"]==[py["steps"]]
    assert len(py["step_s"])==py["steps"] and len(rs["step_s"])==rs["steps"]-1

    n=py["num_layers"]
    h,w=py["bucket"]
    src=np.asarray(Image.open(a.source).convert("RGB").resize((w,h),Image.Resampling.BILINEAR))
    r={"scope":"Fresh independent source-to-PNG generation, sequential, one run per implementation. Shared BF16 DiT/Q8 MLLM weights and 12-step CFG schedule; both streamed DiT/refiners, batched CFG and packed projections. Python streams connector; Rust keeps connector resident. Python also writes conditions and frame zero. No approximate cache or reduced steps.",
       "commands":json.loads((a.run/"commands.json").read_text()),
       "host":{"chip":subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
               "ram_bytes":int(subprocess.check_output(["sysctl","-n","hw.memsize"],text=True)),
               "macos":subprocess.check_output(["sw_vers","-productVersion"],text=True).strip()},
       "revision":(a.run/"revision.txt").read_text().strip(),
       "python":py,"rust":rs,
       "python_os":os_measure(a.run/"python.time"),"rust_os":os_measure(a.run/"rust.time"),
       "storage":{"checkpoint_bytes":sum(Path(l.split("  ",1)[1]).stat().st_size for l in Path("configs/weights.sha256").read_text().splitlines()),
                  "python_major_packages":runtime_packages(),"rust_executable_bytes":Path("rust/target/release/ming-generate").stat().st_size},
       "quality":{}}
    r["storage"]["python_major_packages_bytes"]=sum(v["bytes"] for v in r["storage"]["python_major_packages"].values())
    r["storage"]["output_png_bytes"]={m:sum(f.stat().st_size for f in (a.run/m).glob("*.png")) for m in ["python","rust"]}
    mx.set_default_device(mx.cpu)
    x=mx.load(str(a.run/"python/latents.safetensors"))["latents"].astype(mx.float32)
    y=mx.load(str(a.run/"rust/latents.safetensors"))["latents"].astype(mx.float32)
    r["quality"]["latent"]=errors(np.array(x),np.array(y))
    r["phase_seconds"]={
        "python":{"conditioning":sum(py[k] for k in ["vision_s","llm_s","connector_s"]),"dit_load":py["dit_load_s"],"effective_updates":sum(py["step_s"][:-1]),"decode_export":py["decode_s"]},
        "rust":{"conditioning":sum(rs[k]["seconds"] for k in ["vision","llm","connector"]),"dit_load":rs["dit_load"]["seconds"],"effective_updates":sum(rs["step_s"]),"decode_export":rs["decode_export"]["seconds"]}}
    r["phase_seconds"]["python"]["median_update"]=float(np.median(py["step_s"][:-1]))
    r["phase_seconds"]["rust"]["median_update"]=float(np.median(rs["step_s"]))

    images=[("Source",None,src)]
    for name in [f"layer-{i+1:02d}.png" for i in range(n)]+["composite.png"]:
        x,y=(pixels(a.run/m/name) for m in ["python","rust"])
        assert x.shape==y.shape==(h,w,4)
        ax,ay=x[...,3]>127,y[...,3]>127
        mask=ax|ay
        z={"rgba":errors(x,y),"alpha":errors(x[...,3],y[...,3]),
           "alpha_iou_at_128":float((ax&ay).sum()/mask.sum()) if mask.any() else 1.,
           **alpha_detail(x,y),
           "alpha_coverage_python":float(ax.mean()),"alpha_coverage_rust":float(ay.mean()),
           "black_background_rgb":errors(over(x,0),over(y,0)),
           "white_background_rgb":errors(over(x,255),over(y,255)),
           "pixel_sha256_python":hashlib.sha256(x.tobytes()).hexdigest(),
           "pixel_sha256_rust":hashlib.sha256(y.tobytes()).hexdigest()}
        if name=="composite.png":
            z["source_rgb_mae_python"]=errors(src,over(x,255))["mae"]
            z["source_rgb_mae_rust"]=errors(src,over(y,255))["mae"]
            z["psnr_db_python_vs_rust_white"]=None if z["white_background_rgb"]["rmse"]==0 else float(20*np.log10(255/z["white_background_rgb"]["rmse"]))
        r["quality"][name]=z
        images.append((name,x,y))
    r["quality_scope"] = ("Agreement with Python, not ground truth segmentation or hidden content. "
                          "Occlusion regions use upper-layer transmittance from Python.")
    layers = images[1:-1]
    for (name, _, _), occlusion in zip(layers, layer_occlusion(
            [x for _, x, _ in layers], [y for _, _, y in layers])):
        r["quality"][name]["occlusion"] = occlusion
    # Original once, then one row per paired output. Checkerboard exposes alpha.
    canvas=Image.new("RGB",(2*w,(h+32)*len(images)),(27,30,34))
    draw=ImageDraw.Draw(canvas)
    def checker(arr):
        yy,xx=np.indices(arr.shape[:2])
        v=np.where((xx//16+yy//16)%2,174,223).astype(np.uint8)
        bg=Image.fromarray(np.stack([v,v,v],axis=-1)).convert("RGBA")
        return Image.alpha_composite(bg,Image.fromarray(arr)).convert("RGB")
    draw.text((10,8),"Source",fill="white")
    canvas.paste(Image.fromarray(src),(w//2,32))
    for i,(name,x,y) in enumerate(images[1:],1):
        top=i*(h+32)
        for j,(label,arr) in enumerate([("Python",x),("Rust",y)]):
            draw.text((j*w+10,top+8),f"{label} / {name}",fill="white")
            canvas.paste(checker(arr),(j*w,top+32))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    for f in [a.out,a.out.with_suffix(".webp")]:
        if f.exists():raise FileExistsError(f)
    canvas.save(a.out.with_suffix(".webp"),lossless=True)
    a.out.write_text(json.dumps(r,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({"python_wall":r["python_os"]["wall_s"],"rust_wall":r["rust_os"]["wall_s"],"quality":r["quality"],"storage":r["storage"]},indent=2))


if __name__=="__main__":
    main()

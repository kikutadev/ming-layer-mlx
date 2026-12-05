"""Reproduce native vision/tokenizer/Q8 MoE/connector parity on a real prior run."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from PIL import Image
from ming_layer.pipeline import config, encode_hidden, encode_condition, release
from ming_layer.vision import smart_resize

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    run = json.loads((a.run / "result.json").read_text())
    sha = hashlib.sha256(a.source.read_bytes()).hexdigest()
    if sha != run["input_sha256"]:
        raise ValueError("source hash mismatch")
    mx.set_cache_limit(512 << 20)
    image = Image.open(a.source)
    pc = config("mllm/preprocessor_config.json")
    rgb = image.convert("RGB")
    h, w = smart_resize(rgb.height, rgb.width, 28, 4*28*28, 1024*28*28)
    rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
    h, w = smart_resize(rgb.height, rgb.width, 28, pc["min_pixels"], pc["max_pixels"])
    rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
    native = Path("rust/target/release")
    Path("outputs").mkdir(exist_ok=True)
    report = {"source_sha256": sha, "run": a.run.name, "scope": "Conditioning from reference-resized RGB, not raw-image resizing or generation."}
    with tempfile.TemporaryDirectory(prefix="rust-condition-qa-", dir="outputs") as d:
        d = Path(d)
        rgb.save(d / "rgb.png")
        h_ref, rows, n_text = encode_hidden(image, run["prompt"], report=report)
        c, c2 = encode_condition(h_ref, rows, n_text, report=report)
        mx.eval(h_ref, c, c2)
        release()
        (d/"meta.json").write_text(json.dumps({"grid":[1,h//14,w//14], "prompt":run["prompt"]}))
        def call(name, *args):
            raw = subprocess.check_output([str(native/name), *map(str,args)], text=True)
            report[name] = json.loads(raw)
        call("ming-vision", "weights/vision.safetensors", d/"rgb.png", d/"vision.safetensors")
        call("ming-llm", "weights", d/"vision.safetensors", d/"meta.json", d/"hidden.safetensors")
        call("ming-connector", "weights/official", d/"hidden.safetensors", d/"cond.safetensors", n_text)
        h_native = mx.load(str(d/"hidden.safetensors"))
        cond_native = mx.load(str(d/"cond.safetensors"))
        report["hidden_exact"] = {str(k): bool(mx.array_equal(v,h_native[str(k)]).item()) for k,v in h_ref.items()}
        report["condition_exact"] = {"cond":bool(mx.array_equal(c,cond_native["cond"]).item()),"cond2":bool(mx.array_equal(c2,cond_native["cond2"]).item())}
    a.out.write_text(json.dumps(report, indent=2)+"\n")
    if not all(report["hidden_exact"].values()) or not all(report["condition_exact"].values()):
        raise RuntimeError("native conditioning mismatch")
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    main()

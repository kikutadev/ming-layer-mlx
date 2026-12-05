"""Bounded HTTP range audit of official DiT weights; not full tensor parity."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV = "8cee63bf56703672f8a3a3b0a92fb34b9424d1ec"
BASE = f"https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer/resolve/{REV}/transformer"
LOCAL = ROOT / "weights/dit/ming_image_0.2_design_layer_bf16.safetensors"
INDEX = ROOT / "configs/transformer/diffusion_pytorch_model.safetensors.index.json"
SAMPLES = [
    "all_x_embedder.2-1.weight", "all_final_layer.2-1.linear.weight",
    "context_refiner.0.attention.to_q.weight", "noise_refiner.0.attention.to_k.weight",
    "layers.0.attention.to_q.weight", "layers.0.attention.to_k.weight",
    "layers.0.attention.to_v.weight", "layers.0.attention.norm_q.weight",
    "layers.0.attention.to_out.0.weight", "layers.15.feed_forward.w2.weight",
    "layers.29.attention.to_v.weight", "layers.29.attention.to_out.0.weight",
]

def get_range(shard, start, end):
    n = end - start + 1
    if not 0 < n <= 65536:
        raise ValueError("range exceeds audit budget")
    b = subprocess.check_output(["curl", "-fLsS", "--max-time", "15",
        "--max-filesize", "65536", "--range", f"{start}-{end}",
        f"{BASE}/{shard}?download=true&audit={start}-{end}"])
    if len(b) != n:
        raise ValueError(f"unexpected range length: {len(b)} != {n}")
    return b

def remote_header(shard):
    n = int.from_bytes(get_range(shard, 0, 7), "little")
    return shard, (8+n, json.loads(get_range(shard, 8, 7+n)))

def mapped(key):
    for i, part in enumerate(("to_q", "to_k", "to_v")):
        suffix = f".attention.{part}.weight"
        if key.endswith(suffix):
            return key.replace(suffix, ".attention.qkv.weight"), i
    name = key.replace(".attention.to_out.0.", ".attention.out.").replace(
        ".attention.norm_q.", ".attention.q_norm.").replace(".attention.norm_k.", ".attention.k_norm.")
    for a,b in (("all_x_embedder.2-1.", "x_embedder."), ("all_final_layer.2-1.", "final_layer.")):
        if name.startswith(a):
            name = b + name[len(a):]
    return name, None

def audit():
    weights = json.loads(INDEX.read_text())["weight_map"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        headers = dict(pool.map(remote_header, sorted(set(weights.values()))))
    with LOCAL.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        local = json.loads(f.read(n))
    offset = 8+n
    seen = set()
    for key, shard in weights.items():
        remote = headers[shard][1][key]
        name, part = mapped(key)
        seen.add(name)
        shape = list(remote["shape"])
        if part is not None:
            shape[0] *= 3
        entry = local[name]
        if entry["shape"] != shape or entry["dtype"] != "BF16":
            raise ValueError(f"mapping mismatch: {key}")
    if set(local) - {"__metadata__"} != seen:
        raise ValueError("extra converted tensors")
    def sample(key):
        shard = weights[key]
        base, header = headers[shard]
        src = header[key]
        name, part = mapped(key)
        dst = local[name]
        n = int(np.prod(src["shape"]))
        count = min(1024, n)
        start = (n-count)//2
        width = {"F32":4, "BF16":2}[src["dtype"]]
        a = base + src["data_offsets"][0] + start*width
        raw = get_range(shard, a, a+count*width-1)
        if src["dtype"] == "F32":
            bits = np.frombuffer(raw, dtype="<u4")
            if not np.isfinite(bits.view("<f4")).all():
                raise ValueError("nonfinite source sample")
            expected = ((bits + 0x7fff + ((bits>>16)&1))>>16).astype("<u2")
        else:
            expected = np.frombuffer(raw, dtype="<u2")
        b = offset + dst["data_offsets"][0] + 2*(start+(part or 0)*n)
        with LOCAL.open("rb") as f:
            f.seek(b)
            actual = np.frombuffer(f.read(count*2), dtype="<u2")
        return dict(official=key,local=name,source_dtype=src["dtype"],element_offset=start,
            count=count,equal_count=int(np.count_nonzero(actual==expected)),
            official_range_sha256=hashlib.sha256(raw).hexdigest())
    with ThreadPoolExecutor(max_workers=6) as pool:
        samples = list(pool.map(sample,SAMPLES))
    return dict(official_revision=REV,local_checkpoint=LOCAL.name,
        official_tensor_count=len(weights),local_tensor_count=len(seen),header_mapping_exact=True,
        sampled_elements=sum(x["count"] for x in samples),
        equal_elements=sum(x["equal_count"] for x in samples),
        scope="All indexed shapes and converted dtypes; sampled central FP32-to-BF16 values, not full tensor or inference parity.",
        samples=samples)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    report=audit()
    with a.report.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print({k:v for k,v in report.items() if k!="samples"})

"""Generate checkpoint-specific FP32 RoPE constants, not model weights.

Use the reference NumPy 2.2.6 implementation and its exact rounding.
The Rust runtime embeds the resulting little-endian (cos, sin) pairs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    kind=p.add_mutually_exclusive_group()
    kind.add_argument("--vision", action="store_true", help="generate the vision tower coefficients")
    kind.add_argument("--llm", action="store_true", help="generate the Q8 MLLM coefficients")
    a = p.parse_args()
    if np.__version__ != "2.2.6":
        raise RuntimeError("Use the validated NumPy 2.2.6 for reproducible coefficients")
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.llm:
        cfg = json.loads(Path("configs/mllm/config.json").read_text())["llm_config"]
        rd = int(cfg["head_dim"] * cfg["partial_rotary_factor"])
        assert rd == 64 and cfg["rope_theta"] == 600000
        inv = 1.0 / (cfg["rope_theta"] ** (np.arange(0, rd, 2, dtype=np.int64).astype(np.float32) / rd))
        angle = np.arange(32768, dtype=np.float32)[:, None] * inv[None]
        pairs = np.stack([np.cos(angle), np.sin(angle)], axis=-1).astype("<f4")
        with a.output.open("xb") as out:
            out.write(pairs.tobytes())
        print(a.output.stat().st_size, hashlib.sha256(a.output.read_bytes()).hexdigest())
        return
    if a.vision:
        cfg = json.loads(Path("configs/mllm/config.json").read_text())["vision_config"]
        assert cfg["hidden_size"] // cfg["num_heads"] == 80
        inv = 10000. ** (-np.arange(0, 40, 2, dtype=np.float32) / 40)
        angle = np.arange(2048, dtype=np.float32)[:, None] * inv[None]
        pairs = np.stack([np.cos(angle), np.sin(angle)], axis=-1).astype("<f4")
        with a.output.open("xb") as out:
            out.write(pairs.tobytes())
        print(a.output.stat().st_size, hashlib.sha256(a.output.read_bytes()).hexdigest())
        return
    config = json.loads(Path("configs/transformer/config.json").read_text())
    assert config["axes_dims"] == [32, 48, 48]
    assert config["axes_lens"] == [20480, 512, 512]
    assert config["rope_theta"] == 256.0
    with a.output.open("xb") as out:
        for dim, length in zip(config["axes_dims"], config["axes_lens"]):
            freq = 1.0 / (config["rope_theta"] ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
            angle = np.outer(np.arange(length, dtype=np.float64), freq).astype(np.float32)
            pairs = np.stack([np.cos(angle), np.sin(angle)], axis=-1).astype("<f4")
            out.write(pairs.tobytes())
    print(a.output.stat().st_size, hashlib.sha256(a.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

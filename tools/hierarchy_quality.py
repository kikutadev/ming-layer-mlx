"""Prepare and evaluate a two-pass native Ming experiment without editing layers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(path):
    r = json.loads((path / "result.json").read_text())
    if r["stage"] != "generated_pending_visual_qa":
        raise ValueError("run incomplete")
    files = sorted(path.glob("layer-*.png"))
    if len(files) != r["num_layers"]:
        raise ValueError("unexpected layer count")
    layers = [Image.open(f).convert("RGBA") for f in files]
    if not layers or any(im.size != layers[0].size for im in layers):
        raise ValueError("layer geometry mismatch")
    return r, layers


def composite(layers):
    out = Image.new("RGBA", layers[0].size)
    for layer in reversed(layers):
        out.alpha_composite(layer)
    return out


def prepare(parent, dest):
    """Do not call until the parent foreground has passed visual review."""
    r, layers = read_run(parent)
    if len(layers) != 2:
        raise ValueError("expected foreground and background")
    if dest.exists():
        raise FileExistsError(dest)
    # Uniform backdrop only; keep the complete native canvas and geometry.
    neutral = Image.new("RGBA", layers[0].size, (128, 128, 128, 255))
    neutral.alpha_composite(layers[0])
    with dest.open("xb") as f:
        neutral.convert("RGB").save(f, format="PNG")
    return {"parent_source_sha256": r["input_sha256"],
            "foreground_sha256": sha(parent / "layer-01.png"),
            "second_input_sha256": sha(dest), "size": list(neutral.size)}


def alpha_metrics(reference, candidate):
    a = np.asarray(reference.getchannel("A"), dtype=np.float64) / 255
    b = np.asarray(candidate.getchannel("A"), dtype=np.float64) / 255
    union = np.maximum(a, b).sum()
    return {
        "soft_alpha_iou": float(np.minimum(a, b).sum() / union) if union else 1.,
        "candidate_alpha_outside_parent_fraction": float(np.maximum(b-a, 0).sum() / max(b.sum(), 1e-12)),
        "parent_alpha_missing_fraction": float(np.maximum(a-b, 0).sum() / max(a.sum(), 1e-12)),
    }


def evaluate(parent, child, source, neutral_input, dest):
    p, pl = read_run(parent)
    c, cl = read_run(child)
    if len(pl) != 2 or len(cl) < 2:
        raise ValueError("unexpected hierarchy")
    if sha(source) != p["input_sha256"] or sha(neutral_input) != c["input_sha256"]:
        raise ValueError("source provenance mismatch")
    if any(p[k] != c[k] for k in ("model", "source_revision", "resolution", "steps", "cfg", "seed")):
        raise ValueError("unmatched generation settings")
    if pl[0].size != cl[0].size or pl[0].size != Image.open(neutral_input).size:
        raise ValueError("canvas mismatch; do not silently rescale layers")
    expected_neutral = Image.new("RGBA", pl[0].size, (128,128,128,255))
    expected_neutral.alpha_composite(pl[0])
    if expected_neutral.convert("RGB").tobytes() != Image.open(neutral_input).convert("RGB").tobytes():
        raise ValueError("neutral input does not derive from parent foreground")
    # The final child layer is the disposable neutral background.
    foreground = composite(cl[:-1])
    merged = composite(cl[:-1] + [pl[1]])
    original = Image.open(source).convert("RGB").resize(merged.size, Image.Resampling.LANCZOS)
    def mae(a, b):
        return float(np.abs(np.asarray(a.convert("RGB"), dtype=np.float32) -
                            np.asarray(b.convert("RGB"), dtype=np.float32)).mean())
    result = {
        "scope": "Parent-relative silhouette and source composite diagnostics; not semantic or hidden-region ground truth. Visual review required.",
        "parent_source_sha256": p["input_sha256"],
        "second_input_sha256": c["input_sha256"],
        "parent_foreground_sha256": sha(parent / "layer-01.png"),
        "parent_background_sha256": sha(parent / "layer-02.png"),
        "size": list(merged.size),
        "parent_source_mae": mae(composite(pl), original),
        "hierarchy_source_mae": mae(merged, original),
        "foreground": alpha_metrics(pl[0], foreground),
        "per_part_outside_parent_fraction": [alpha_metrics(pl[0], im)["candidate_alpha_outside_parent_fraction"] for im in cl[:-1]],
        "total_generation_s": p["total_s"] + c["total_s"],
    }
    dest.mkdir(parents=True, exist_ok=False)
    merged.save(dest / "composite.png")
    foreground.save(dest / "foreground.png")
    (dest / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("parent", type=Path)
    p.add_argument("dest", type=Path)
    p = sub.add_parser("evaluate")
    for name in ("parent", "child", "source", "neutral_input", "dest"):
        p.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.action == "prepare":
        result = prepare(a.parent, a.dest)
    else:
        result = evaluate(a.parent, a.child, a.source, a.neutral_input, a.dest)
    print(json.dumps(result, indent=2))

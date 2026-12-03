"""Fixed-position RGB-only layer edit, measured in premultiplied sRGB."""
import numpy as np


def fixed_edit_metrics(baseline, candidate):
    """Desaturate each layer independently without modifying its alpha.
    Composite contributions are alpha * upper transmittance * RGB.
    Error of the edit delta excludes pre-existing reconstruction differences.
    No image completion, segmentation ground truth or speed claim.
    """
    def contributions(stack):
        arrays = [np.asarray(x, dtype=np.float64) for x in stack]
        if not arrays or any(x.shape != arrays[0].shape for x in arrays):
            raise ValueError("invalid stack")
        t = np.ones(arrays[0].shape[:2])
        base = np.zeros_like(arrays[0][..., :3])
        deltas, weights = [], []
        for x in arrays:
            rgb = x[..., :3]
            a = x[..., 3] / 255
            w = a * t
            gray = rgb @ np.array([.2126, .7152, .0722])
            base += w[..., None] * rgb
            deltas.append(w[..., None] * (gray[..., None] - rgb))
            weights.append(w)
            t *= 1 - a
        return base, deltas, weights
    if len(baseline) != len(candidate):
        raise ValueError("different layer counts")
    a, ad, aw = contributions(baseline)
    b, bd, bw = contributions(candidate)
    rows = []
    for x, y, u, v in zip(ad, bd, aw, bw):
        union = np.maximum(u, v).sum()
        err = np.abs(x-y).mean(axis=-1)
        rows.append(dict(
            edited_composite_mae=float(np.abs((a+x)-(b+y)).mean()),
            edit_delta_mae=float(err.mean()),
            edit_delta_visible_normalized=float(err.sum()/union) if union else None,
            visible_weight_fraction=float(np.maximum(u,v).mean()),
        ))
    return rows

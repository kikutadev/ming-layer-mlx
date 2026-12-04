"""Reference-relative layer agreement, separated by upper-layer transmittance."""
import numpy as np


def layer_occlusion(baseline, candidate):
    """Input RGBA arrays in front-to-back order, uint8.
    Occlusion weights come only from the baseline, not a ground-truth mask.
    """
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("empty or mismatched layer stack")
    shape = np.asarray(baseline[0]).shape
    if len(shape) != 3 or shape[-1] != 4:
        raise ValueError("expected H×W×4")
    transmission = np.ones(shape[:2], dtype=np.float64)
    rows = []
    for a, b in zip(baseline, candidate):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        if a.shape != shape or b.shape != shape:
            raise ValueError("layer size mismatch")
        aa, ba = a[..., 3] / 255, b[..., 3] / 255
        intersection, union = np.minimum(aa, ba), np.maximum(aa, ba)
        diff = np.abs(a[..., :3] * aa[..., None] - b[..., :3] * ba[..., None]).mean(axis=-1)
        row = {}
        for name, weight in (("visible", transmission), ("occluded", 1 - transmission)):
            mass = float((union * weight).sum())
            row[name + "_soft_alpha_iou"] = float((intersection * weight).sum() / mass) if mass else None
            # Normalize by union alpha mass, so unrelated empty pixels do not dilute the error.
            row[name + "_premult_rgb_error"] = float((diff * weight).sum() / mass) if mass else None
        mass = float(aa.sum())
        row["reference_visible_alpha_fraction"] = float((aa * transmission).sum() / mass) if mass else None
        rows.append(row)
        transmission *= 1 - aa
    return rows

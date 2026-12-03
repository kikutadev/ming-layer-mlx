"""Original-preserving fixed-position color editing from one RGBA layer."""
import numpy as np


def visible_alpha(stack, target):
    trans = np.ones(stack[target].shape[:2], dtype=np.float64)
    for x in stack[:target]:
        trans *= 1 - x[...,3]/255
    return trans * (stack[target][...,3]/255)


def recolor(source, alpha):
    """Apply grayscale to source RGB only, with the given soft mask."""
    x = np.asarray(source, dtype=np.float64)
    gray = x @ np.array([.2126,.7152,.0722])
    return np.rint(np.clip(x+(gray[...,None]-x)*alpha[...,None],0,255)).astype(np.uint8)


def compare_masks(ref, candidate):
    union = np.maximum(ref,candidate).sum()
    return dict(soft_iou=float(np.minimum(ref,candidate).sum()/union) if union else None,
                excess_fraction=float(np.maximum(candidate-ref,0).sum()/max(candidate.sum(),1e-12)),
                missed_fraction=float(np.maximum(ref-candidate,0).sum()/max(ref.sum(),1e-12)),
                outside_reference_alpha_5pct=float(candidate[ref<.05].sum()/max(candidate.sum(),1e-12)))

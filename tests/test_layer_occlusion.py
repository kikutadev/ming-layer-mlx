import numpy as np
from research.layer_occlusion import layer_occlusion


def rgba(alpha, rgb=100):
    a = np.zeros((1, len(alpha), 4), dtype=np.uint8)
    a[..., :3] = rgb
    a[..., 3] = alpha
    return a


def test_hidden_duplicate_distinguished_from_visible():
    upper = rgba([255, 0])
    lower = rgba([0, 255])
    duplicate = rgba([255, 255])
    top, bottom = layer_occlusion([upper, lower], [upper, duplicate])
    assert top["occluded_soft_alpha_iou"] is None
    assert bottom["visible_soft_alpha_iou"] == 1
    assert bottom["occluded_soft_alpha_iou"] == 0
    assert bottom["occluded_premult_rgb_error"] == 100
    assert bottom["reference_visible_alpha_fraction"] == 1


def test_fractional_upper_layer_and_exact_comparison():
    upper, lower = rgba([128]), rgba([255])
    bottom = layer_occlusion([upper, lower], [upper, lower])[1]
    assert np.isclose(bottom["reference_visible_alpha_fraction"], 127 / 255)
    for key in ("visible", "occluded"):
        assert bottom[key + "_soft_alpha_iou"] == 1
        assert bottom[key + "_premult_rgb_error"] == 0


def test_hidden_rgb_is_ignored_when_alpha_zero():
    a, b = rgba([0], 1), rgba([0], 255)
    row = layer_occlusion([a], [b])[0]
    assert all(value is None for value in row.values())

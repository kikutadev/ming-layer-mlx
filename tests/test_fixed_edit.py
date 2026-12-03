import numpy as np
from research.fixed_edit import fixed_edit_metrics


def rgba(rgb, alpha):
    return np.array([[list(rgb)+[alpha]]],dtype=np.uint8)


def test_hidden_rgb_irrelevant_to_fixed_color_edit():
    top = rgba((100,20,10),255)
    a = rgba((255,0,0),255)
    b = rgba((0,255,0),255)
    result = fixed_edit_metrics([top,a],[top,b])
    assert result[0]["edited_composite_mae"] == 0
    assert result[1]["edit_delta_visible_normalized"] is None
    assert result[1]["edit_delta_mae"] == 0


def test_translucent_top_keeps_lower_contribution():
    top = rgba((20,20,20),128)
    a = rgba((255,0,0),255)
    b = rgba((0,255,0),255)
    result = fixed_edit_metrics([top,a],[top,b])
    assert result[1]["edit_delta_mae"] > 0
    assert np.isclose(result[1]["visible_weight_fraction"],127/255)


def test_same_stack_has_zero_edit_error():
    a=rgba((255,30,0),220)
    r=fixed_edit_metrics([a],[a])[0]
    assert r["edited_composite_mae"] == 0
    assert r["edit_delta_mae"] == 0

import numpy as np
from research.visible_target import visible_alpha,recolor,compare_masks

def test_preserves_outside_mask_and_uses_source():
    source=np.array([[[255,0,0],[255,0,0]]],dtype=np.uint8)
    out=recolor(source,np.array([[0.,1.]]))
    assert np.array_equal(out[0,0],source[0,0])
    assert np.array_equal(out[0,1],[54,54,54])

def test_visible_alpha_and_leak():
    top=np.zeros((1,2,4),dtype=np.uint8);top[0,0,3]=255
    lower=np.full_like(top,255)
    a=visible_alpha([top,lower],1)
    assert np.array_equal(a,[[0,1]])
    r=compare_masks(a,np.ones_like(a))
    assert r['soft_iou']==.5 and r['excess_fraction']==.5 and r['missed_fraction']==0

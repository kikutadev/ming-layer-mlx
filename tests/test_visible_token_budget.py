import numpy as np
from research.visible_token_budget import budget


def test_opaque_only_and_reference_frames_retained():
    a=np.zeros((16,32,4),dtype=np.uint8)
    a[:,:16,3]=255
    a[:,16:,3]=254
    b=np.zeros_like(a)
    r=budget([a,b])
    assert r['patches']==1
    assert r['exported_tokens']==4
    assert r['image_tokens']==8
    assert r['image_fraction']==.125


def test_partial_patch_is_not_counted():
    a=np.full((16,16,4),255,dtype=np.uint8)
    a[0,0,3]=254
    assert budget([a,a])['patches']==0

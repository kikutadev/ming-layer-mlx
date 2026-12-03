import numpy as np
from PIL import Image
from research.gallery.evaluate_comic_panels import masks, split, merge


def test_panel_masks_partition_canvas():
    for size in [(512,512),(2048,2048)]:
        a=masks(size)
        assert a.shape==(5,size[1],size[0])
        assert np.all(a.sum(axis=0)==255)
        assert np.all(a[:4].sum(axis=(1,2))>0)
        assert a[4,0,0]==255


def test_geometric_control_preserves_rgb_exactly():
    pixels=np.random.default_rng(42).integers(0,256,(128,128,3),dtype=np.uint8)
    source=Image.fromarray(pixels)
    assert np.array_equal(np.asarray(merge(split(source))),pixels)

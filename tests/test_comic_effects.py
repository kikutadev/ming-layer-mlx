import numpy as np
from PIL import Image
from research.gallery.evaluate_comic_effects import composite, diagnostics

def test_opaque_top_hides_lower_contribution():
    layers=[Image.new('RGBA',(32,32),c) for c in ['red','green','blue','white']]
    rows=diagnostics(layers,Image.new('RGB',(32,32),'red'))
    for row in rows.values():
        assert row['raw_alpha']==[1,1,1,1]
        assert row['visible_alpha']==[1,0,0,0]
        assert row['source_rgb_mae']==0
    assert composite(layers,omit=[0]).getpixel((0,0))==(0,128,0,255)

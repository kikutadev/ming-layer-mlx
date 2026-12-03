"""Strict weight conversion for official single-frame RGBA VAE."""
import re
import mlx.core as mx
from .vae import LayerVAE,Conv,UpBlock

def load_vae(path,config,*,tile_rows=0,eval_resnets=False):
    if tile_rows<0:raise ValueError("tile_rows must be nonnegative")
    model=LayerVAE(config)
    weights={}
    for k,v in mx.load(str(path)).items():
        if ".time_conv." in k:
            continue
        for prefix in ("encoder","decoder"):
            k=k.replace(prefix+".mid_block.resnets.0.",prefix+".mid_res0.")
            k=k.replace(prefix+".mid_block.resnets.1.",prefix+".mid_res1.")
            k=k.replace(prefix+".mid_block.attentions.0.",prefix+".mid_attn.")
        k=re.sub(r"\.upsamplers\.0\.resample\.1\.",".upsampler.conv.",k)
        k=re.sub(r"(encoder\.down_blocks\.\d+)\.resample\.1\.",r"\1.conv.",k)
        if k.endswith(".gamma"):
            v=v.reshape(-1)
        elif k.endswith(".weight") and v.ndim>=4:
            if v.ndim==5:
                v=v[:,:,-1]
            v=v.transpose(0,2,3,1)
        weights[k]=v.astype(mx.bfloat16)
    model.load_weights(list(weights.items()),strict=True)
    mx.eval(model.parameters())
    if tile_rows or eval_resnets:configure_vae_tiles(model,tile_rows,eval_resnets=eval_resnets)
    return model


def configure_vae_tiles(model,tile_rows,*,eval_resnets=False):
    if tile_rows<0:raise ValueError("tile_rows must be nonnegative")
    for m in model.modules():
        if isinstance(m,Conv):m.tile_rows=tile_rows
        elif isinstance(m,UpBlock):m.eval_resnets=bool(tile_rows or eval_resnets)
    return model

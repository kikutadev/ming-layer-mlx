"""Single-image BailingMM2 vision encoder, native MLX; official patch/merge ordering."""
import math
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from PIL import Image
from .llm import RMSNorm, rotate_half

def smart_resize(h,w,f,min_pixels,max_pixels):
    if min(h,w)<f or max(h,w)/min(h,w)>200:raise ValueError("invalid aspect ratio")
    hh,ww=round(h/f)*f,round(w/f)*f
    if hh*ww>max_pixels:
        b=math.sqrt(h*w/max_pixels);hh,ww=math.floor(h/b/f)*f,math.floor(w/b/f)*f
    elif hh*ww<min_pixels:
        b=math.sqrt(min_pixels/(h*w));hh,ww=math.ceil(h*b/f)*f,math.ceil(w*b/f)*f
    return hh,ww

def preprocess(image,cfg):
    p=cfg["patch_size"];s=cfg["merge_size"];t=cfg["temporal_patch_size"]
    im=image.convert("RGB")
    # process_vision_info first aligns/caps the original image, then the processor resizes again.
    h0,w0=smart_resize(im.height,im.width,p*s,4*28*28,1024*28*28)
    if (w0,h0)!=im.size:im=im.resize((w0,h0),Image.Resampling.BICUBIC)
    h,w=smart_resize(im.height,im.width,p*s,cfg["min_pixels"],cfg["max_pixels"])
    x=np.asarray(im.resize((w,h),Image.Resampling.BICUBIC),dtype=np.float32)/255
    x=(x-np.array(cfg["image_mean"],np.float32))/np.array(cfg["image_std"],np.float32)
    x=np.repeat(x.transpose(2,0,1)[None],t,axis=0)
    gh,gw=h//p,w//p
    x=x.reshape(1,t,3,gh//s,s,p,gw//s,s,p).transpose(0,3,6,4,7,2,1,5,8)
    return x.reshape(gh*gw,-1),(1,gh,gw)

def layout(grid,cfg):
    t,h,w=grid;s=cfg["spatial_merge_size"]
    if t!=1 or h%s or w%s:raise ValueError("single image with merge-aligned grid required")
    pos=np.stack(np.meshgrid(np.arange(h),np.arange(w),indexing="ij"),-1)
    pos=pos.reshape(h//s,s,w//s,s,2).transpose(0,2,1,3,4).reshape(-1,2)
    idx=np.arange(h//s*w//s).reshape(h//s,w//s)
    step=cfg["window_size"]//s//cfg["patch_size"]
    chunks=[idx[y:y+step,x:x+step].ravel() for y in range(0,h//s,step) for x in range(0,w//s,step)]
    order=np.concatenate(chunks)
    tokens=(order[:,None]*s*s+np.arange(s*s)[None]).ravel()
    ids=np.repeat(np.arange(len(chunks)),[len(c)*s*s for c in chunks])
    half=cfg["hidden_size"]//cfg["num_heads"]//2
    inv=10000.**(-np.arange(0,half,2,dtype=np.float32)/half)
    f=(pos[tokens,:,None].astype(np.float32)*inv[None,None,:]).reshape(h*w,-1)
    freqs=np.concatenate([f,f],axis=-1)
    return order,tokens,ids,freqs

class PatchEmbed(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.proj=nn.Linear(cfg["in_channels"]*cfg["temporal_patch_size"]*cfg["patch_size"]**2,cfg["hidden_size"],bias=False)
    def __call__(self,x):return self.proj(x)

class Attention(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg["hidden_size"];self.heads=cfg["num_heads"];self.hd=d//self.heads
        self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
    def __call__(self,x,c,s,mask):
        n,d=x.shape
        q,k,v=mx.split(self.qkv(x).reshape(n,3,self.heads,self.hd).transpose(1,2,0,3),3,axis=0)
        def rope(a):
            a=a.astype(mx.float32)
            return (a*c+rotate_half(a)*s).astype(x.dtype)
        q,k=rope(q),rope(k)
        o=mx.fast.scaled_dot_product_attention(q,k,v,scale=self.hd**-.5,mask=mask)
        return self.proj(o[0].transpose(1,0,2).reshape(n,d))

class MLP(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg["hidden_size"];i=cfg["intermediate_size"]
        self.gate_proj=nn.Linear(d,i);self.up_proj=nn.Linear(d,i);self.down_proj=nn.Linear(i,d)
    def __call__(self,x):return self.down_proj(nn.silu(self.gate_proj(x))*self.up_proj(x))

class Block(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg["hidden_size"]
        self.norm1=RMSNorm(d,1e-6);self.norm2=RMSNorm(d,1e-6);self.attn=Attention(cfg);self.mlp=MLP(cfg)
    def __call__(self,x,c,s,mask):
        x=x+self.attn(self.norm1(x),c,s,mask)
        return x+self.mlp(self.norm2(x))

class Merger(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg["hidden_size"];self.d=d*cfg["spatial_merge_size"]**2
        self.ln_q=RMSNorm(d,1e-6)
        self.mlp=[nn.Linear(self.d,self.d),nn.GELU(),nn.Linear(self.d,cfg["out_hidden_size"])]
    def __call__(self,x):
        x=self.ln_q(x).reshape(-1,self.d)
        for m in self.mlp:x=m(x)
        return x

class VisionTower(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        self.patch_embed=PatchEmbed(cfg);self.blocks=[Block(cfg) for _ in range(cfg["depth"])];self.merger=Merger(cfg)
    def __call__(self,x,grid):
        order,tokens,ids,freqs=layout(grid,self.cfg)
        c,s=mx.array(np.cos(freqs))[None,None],mx.array(np.sin(freqs))[None,None]
        mask=mx.array(ids[:,None]==ids[None,:])
        x=self.patch_embed(x)[mx.array(tokens)]
        for i,block in enumerate(self.blocks):
            x=block(x,c,s,None if i in self.cfg["fullatt_block_indexes"] else mask)
            mx.eval(x)
        return self.merger(x)[mx.array(np.argsort(order))]

class VisionEncoder(nn.Module):
    def __init__(self,cfg):
        super().__init__();v=cfg["vision_config"];d=cfg["llm_config"]["hidden_size"]
        self.vision=VisionTower(v);self.linear_proj=[nn.Linear(v["out_hidden_size"],d)]
        for _ in range(1,cfg["mlp_depth"]):self.linear_proj.extend([nn.GELU(),nn.Linear(d,d)])
    def __call__(self,patches,grid):
        x=self.vision(patches.astype(self.vision.patch_embed.proj.weight.dtype),grid)
        for m in self.linear_proj:x=m(x)
        return x/mx.maximum(mx.linalg.norm(x.astype(mx.float32),axis=-1,keepdims=True),1e-12).astype(x.dtype)
    @classmethod
    def load(cls,path,cfg,dtype=mx.bfloat16):
        model=cls(cfg)
        w=mx.load(str(path));k="vision.patch_embed.proj.weight"
        w[k]=w[k].reshape(w[k].shape[0],-1)
        model.load_weights([(k,v.astype(dtype)) for k,v in w.items()],strict=True)
        mx.eval(model.parameters())
        return model

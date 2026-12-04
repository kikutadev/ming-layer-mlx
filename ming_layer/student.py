"""Experimental direct latent student for the 30-second target.

NOT pretrained Ming weights. Learns from native teacher layer latents.
The input is the original image VAE latent and existing prompt/image
conditions, never the teacher output. Spatial-local convolutions plus
coarse text and cross-layer attention avoid quadratic full-frame attention.
"""
import mlx.core as mx
import mlx.nn as nn


class LayerMixer(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.heads=heads
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.out=nn.Linear(width,width,bias=False)

    def __call__(self,x):
        # [B,H,W,F,D]: interact only with other layers at each spatial site.
        b,h,w,f,d=x.shape
        z=self.norm(x).reshape(b*h*w,f,d)
        q,k,v=[a.reshape(b*h*w,f,self.heads,d//self.heads).transpose(0,2,1,3)
               for a in mx.split(self.qkv(z),3,axis=-1)]
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=(d//self.heads)**-.5)
        y=y.transpose(0,2,1,3).reshape(b,h,w,f,d)
        return x+self.out(y)


class DirectLayerStudent(nn.Module):
    def __init__(self,width=128,heads=4,max_layers=16,cond_dim=3840,channels=16):
        super().__init__()
        if width%heads or width<16:raise ValueError("invalid width")
        self.width=width;self.heads=heads;self.max_layers=max_layers;self.channels=channels
        self.encoder=nn.Conv2d(channels,width,kernel_size=4,stride=4)
        self.local=nn.Conv2d(width,width,kernel_size=3,padding=1,groups=width)
        self.layer_embed=nn.Embedding(max_layers,width)
        self.count_embed=nn.Embedding(max_layers+1,width)
        self.context=nn.Linear(cond_dim,width,bias=False)
        self.context_norm=nn.LayerNorm(width)
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.value=nn.Linear(width,width,bias=False)
        self.text_out=nn.Linear(width,width,bias=False)
        self.mixer=LayerMixer(width,heads)
        self.spatial=nn.Conv2d(width,width,kernel_size=3,padding=1,groups=width)
        self.ffn=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
        self.decode=nn.Linear(width,4*4*channels)
        self.refine=nn.Conv2d(channels*2,channels,kernel_size=3,padding=1)

    def __call__(self,reference,cond,num_layers):
        if reference.ndim!=4 or reference.shape[1]!=self.channels or cond.ndim!=3:
            raise ValueError("reference [B,C,H,W], condition [B,T,D] required")
        if not 1<=num_layers<=self.max_layers or reference.shape[0]!=cond.shape[0]:
            raise ValueError("invalid layer count or batch")
        b,c,h,w=reference.shape;f=num_layers;d=self.width
        ref=reference.transpose(0,2,3,1)
        padded=mx.pad(ref,[(0,0),(0,(-h)%4),(0,(-w)%4),(0,0)])
        z=self.encoder(padded);z=z+nn.gelu(self.local(z))
        gh,gw=z.shape[1:3]
        layer=self.layer_embed(mx.arange(f))+self.count_embed(mx.array([f]))
        z=z[:,:,:,None,:]+layer[None,None,None,:,:]
        # One shared text K/V set per image, all coarse layer queries in one SDPA.
        ctx=self.context_norm(self.context(cond))
        q=self.query(z).reshape(b,gh*gw*f,self.heads,d//self.heads).transpose(0,2,1,3)
        k,v=[fn(ctx).reshape(b,-1,self.heads,d//self.heads).transpose(0,2,1,3) for fn in (self.key,self.value)]
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=(d//self.heads)**-.5)
        z=z+self.text_out(y.transpose(0,2,1,3).reshape(b,gh,gw,f,d))
        z=self.mixer(z).transpose(0,3,1,2,4).reshape(b*f,gh,gw,d)
        z=z+nn.gelu(self.spatial(z));z=z+self.ffn(z)
        y=self.decode(z).reshape(b*f,gh,gw,4,4,c).transpose(0,1,3,2,4,5).reshape(b*f,gh*4,gw*4,c)
        y=y[:,:h,:w,:]
        r=mx.broadcast_to(ref[:,None],(b,f,h,w,c)).reshape(b*f,h,w,c)
        y=y+self.refine(mx.concatenate([y,r],axis=-1))
        return y.reshape(b,f,h,w,c).transpose(0,4,1,2,3)


def latent_loss(pred,target):
    if pred.shape!=target.shape:raise ValueError("teacher shape mismatch")
    # Each layer contributes equally, rather than averaging away small parts.
    delta=pred.astype(mx.float32)-target.astype(mx.float32)
    return mx.mean(mx.sqrt(delta*delta+1e-4)-.01)

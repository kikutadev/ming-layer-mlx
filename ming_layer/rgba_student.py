"""Experimental RGBA student using frozen Ming spatial vision and VAE features."""
import mlx.core as mx
import mlx.nn as nn
from .student import LayerMixer


def resize_grid(x,h,w):
    """Bilinear resize to an exact shape, NHWC, half-pixel centers."""
    sh,sw=x.shape[1:3]
    def coords(n,m):
        q=mx.clip((mx.arange(m,dtype=mx.float32)+.5)*n/m-.5,0,n-1)
        lo=q.astype(mx.int32)
        return lo,mx.minimum(lo+1,n-1),q-lo
    a,b,t=coords(sh,h);u,v,s=coords(sw,w)
    y=mx.take(x,a,axis=1)*(1-t[None,:,None,None])+mx.take(x,b,axis=1)*t[None,:,None,None]
    return mx.take(y,u,axis=2)*(1-s[None,None,:,None])+mx.take(y,v,axis=2)*s[None,None,:,None]


class SpatialBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.spatial=nn.Conv2d(width,width,3,padding=1,groups=width)
        self.expand=nn.Linear(width,width*2)
        self.project=nn.Linear(width*2,width)

    def __call__(self,x):
        return x+self.project(nn.gelu(self.expand(self.spatial(self.norm(x)))))


class RGBAStudent(nn.Module):
    """Shared layer head. Input source RGB, frozen feature maps and prompt tokens.

    Output [B,F,H,W,4] (RGB in [0,1], alpha logits); all layers are predicted
    jointly. RGB source skip preserves available detail; the learned residual
    can synthesize colors behind occluders. It is not a frozen mask extraction.
    """
    def __init__(self,width=192,heads=6,max_layers=16,vision_dim=2048,cond_dim=3840,depth=3):
        super().__init__()
        if width%heads:raise ValueError("width must divide into heads")
        self.width=width;self.heads=heads;self.max_layers=max_layers
        self.vis=nn.Linear(vision_dim,width)
        self.src=nn.Conv2d(16,width,3,padding=1)
        self.layer=nn.Embedding(max_layers,width)
        self.count=nn.Embedding(max_layers+1,width)
        self.text=nn.Linear(cond_dim,width)
        self.q=nn.Linear(width,width,bias=False)
        self.k=nn.Linear(width,width,bias=False)
        self.v=nn.Linear(width,width,bias=False)
        self.textout=nn.Linear(width,width)
        self.mixer=LayerMixer(width,heads)
        self.blocks=[SpatialBlock(width) for _ in range(depth)]
        self.head=nn.Linear(width,8*8*4)
        # Initialize RGB residual to zero; alpha starts neutral for every layer.
        self.head.weight=mx.zeros_like(self.head.weight)
        self.head.bias=mx.zeros_like(self.head.bias)

    def __call__(self,rgb,ref,vision,cond,n,layer_context=None):
        b,c,h,w=ref.shape;d=self.width
        if c!=16 or rgb.shape!=(b,8*h,8*w,3) or vision.shape[0]!=b or cond.shape[0]!=b or not 1<=n<=self.max_layers:
            raise ValueError("inconsistent source/feature shape")
        z=self.src(ref.transpose(0,2,3,1))
        coarse=self.vis(vision)
        gh,gw=coarse.shape[1:3]
        queries=coarse[:,:,:,None,:]+(self.layer(mx.arange(n))+self.count(mx.array([n])))[None,None,None,:,:]
        if layer_context is not None:
            if layer_context.shape!=(b,n,cond.shape[-1]):
                raise ValueError("layer context shape mismatch")
            # Reuse the text projection for the exact layer-description tokens.
            # Per-token RMS normalizes the scale independently of prompt length.
            lc=layer_context/mx.sqrt(mx.mean(layer_context**2,axis=-1,keepdims=True)+1e-6)
            queries=queries+self.text(lc)[:,None,None]
        ctx=self.text(cond)
        q=self.q(queries).reshape(b,gh*gw*n,self.heads,d//self.heads).transpose(0,2,1,3)
        k,v=[f(ctx).reshape(b,-1,self.heads,d//self.heads).transpose(0,2,1,3) for f in (self.k,self.v)]
        cross=mx.fast.scaled_dot_product_attention(q,k,v,scale=(d//self.heads)**-.5)
        queries=queries+self.textout(cross.transpose(0,2,1,3).reshape(b,gh,gw,n,d))
        queries=self.mixer(queries).transpose(0,3,1,2,4).reshape(b*n,gh,gw,d)
        z=resize_grid(queries,h,w)+mx.broadcast_to(z[:,None],(b,n,h,w,d)).reshape(b*n,h,w,d)
        for block in self.blocks:z=block(z)
        out=self.head(z).reshape(b,n,h,w,8,8,4).transpose(0,1,2,4,3,5,6).reshape(b,n,h*8,w*8,4)
        rgb_out=mx.clip(rgb[:,None]+out[...,:3],0,1)
        return mx.concatenate([rgb_out,out[...,3:]],axis=-1)


def rgba_from_logits(pred):
    return mx.concatenate([pred[...,:3],mx.sigmoid(pred[...,3:])],axis=-1)


def composite(rgba):
    """Premultiplied RGB/alpha, front-to-back layer order."""
    rgb=mx.zeros_like(rgba[:,0,...,:3]);a=mx.zeros_like(rgba[:,0,...,3:])
    for i in reversed(range(rgba.shape[1])):
        p=rgba[:,i];pa=p[...,3:]
        rgb=p[...,:3]*pa+rgb*(1-pa)
        a=pa+a*(1-pa)
    return mx.concatenate([rgb,a],axis=-1)


def loss_rgba(pred,target,*,calibrated=False):
    """Balance every layer's occupied/unoccupied area; retain hidden supervision."""
    if pred.shape!=target.shape:raise ValueError("target shape mismatch")
    a=target[...,3:];logit=pred[...,3:]
    def spatial_mean(v):return mx.mean(v,axis=(2,3,4))
    def normalized(v,w):
        return mx.sum(v*w,axis=(2,3,4))/mx.maximum(mx.sum(w,axis=(2,3,4)),1.)
    # Stable fractional-target BCE; normalize positive and negative separately.
    fg=normalized(mx.logaddexp(mx.zeros_like(logit),-logit),a)
    bg=normalized(mx.logaddexp(mx.zeros_like(logit),logit),1-a)
    alpha_loss=mx.mean(fg+bg)
    rgba=rgba_from_logits(pred);pa=rgba[...,3:]
    premult=mx.abs(rgba[...,:3]*pa-target[...,:3]*a).mean(axis=-1,keepdims=True)
    pm=mx.mean(normalized(premult,a)+spatial_mean(premult))
    # Teacher transmittance, not the current prediction: hidden pixels must
    # still be learned rather than being ignored when they cannot be seen.
    trans=mx.ones_like(a[:,0]);weights=[]
    for i in range(a.shape[1]):
        weights.append(a[:,i]*(2-trans))
        trans=trans*(1-a[:,i])
    rgb=mx.abs(rgba[...,:3]-target[...,:3]).mean(axis=-1,keepdims=True)
    color=mx.mean(normalized(rgb,mx.stack(weights,axis=1)))
    comp=mx.mean(mx.abs(composite(rgba)-composite(target)))
    loss=alpha_loss+2*pm+color+comp
    if calibrated:
        # Balanced BCE alone rewards uncertain 0.5 masks on ambiguous pixels.
        # Dice and unweighted alpha MAE discourage duplicated source layers.
        intersection=mx.sum(pa*a,axis=(2,3,4))
        union=mx.sum(pa+a,axis=(2,3,4))
        dice=1-(2*intersection+1)/(union+1)
        loss=loss+mx.mean(dice)+2*mx.mean(mx.abs(pa-a))
    return loss


class GlobalSpatialBlock(nn.Module):
    """Global spatial attention at the compact vision grid, per layer."""
    def __init__(self,width,heads):
        super().__init__()
        self.heads=heads
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,width*3,bias=False)
        self.proj=nn.Linear(width,width,bias=False)
        self.ffn=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*4),nn.GELU(),nn.Linear(width*4,width))
        self.layers=LayerMixer(width,heads)

    def __call__(self,x):
        b,h,w,n,d=x.shape
        z=self.norm(x).transpose(0,3,1,2,4).reshape(b*n,h*w,d)
        q,k,v=[a.reshape(b*n,h*w,self.heads,d//self.heads).transpose(0,2,1,3)
               for a in mx.split(self.qkv(z),3,axis=-1)]
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=(d//self.heads)**-.5)
        y=y.transpose(0,2,1,3).reshape(b,n,h,w,d).transpose(0,2,3,1,4)
        x=x+self.proj(y)
        x=self.layers(x)
        return x+self.ffn(x)


def transmittance(alpha):
    """Incoming transmittance for each layer, front to back."""
    t=mx.ones_like(alpha[:,0]);rows=[]
    for i in range(alpha.shape[1]):
        rows.append(t)
        t=t*(1-alpha[:,i])
    return mx.stack(rows,axis=1)


def subpixel(x,b,n,h,w,c):
    return x.reshape(b,n,h,w,8,8,c).transpose(0,1,2,4,3,5,6).reshape(b,n,h*8,w*8,c)


class GlobalRGBAStudent(nn.Module):
    """Global/coarse semantic reasoning and fine amodal color/alpha prediction.

    The hidden-color head cannot copy the source behind a fully opaque
    predicted foreground. Visible and hidden content are learned jointly.
    """
    def __init__(self,width=384,heads=6,fine=96,depth=4,max_layers=16,vision_dim=2048,cond_dim=3840):
        super().__init__()
        if width%heads:raise ValueError("width must divide into heads")
        self.width=width;self.heads=heads;self.fine=fine;self.max_layers=max_layers
        self.vision=nn.Linear(vision_dim,width)
        self.image_context=nn.Linear(cond_dim,width)
        self.text=nn.Linear(cond_dim,width)
        self.position=nn.Linear(2,width)
        self.layer=nn.Embedding(max_layers,width)
        self.count=nn.Embedding(max_layers+1,width)
        self.q=nn.Linear(width,width,bias=False)
        self.k=nn.Linear(width,width,bias=False)
        self.v=nn.Linear(width,width,bias=False)
        self.textout=nn.Linear(width,width)
        self.global_blocks=[GlobalSpatialBlock(width,heads) for _ in range(depth)]
        self.to_fine=nn.Linear(width,fine)
        self.source=nn.Conv2d(16,fine,3,padding=1)
        self.local_blocks=[SpatialBlock(fine) for _ in range(3)]
        self.head=nn.Linear(fine,8*8*7)
        self.hidden_base=nn.Linear(width,3)
        self.head.weight=mx.zeros_like(self.head.weight)
        self.head.bias=mx.zeros_like(self.head.bias)

    def __call__(self,rgb,ref,vision,cond,n,layer_context):
        lc,ic=layer_context
        b,c,h,w=ref.shape;d=self.width
        gh,gw=vision.shape[1:3]
        if (c!=16 or rgb.shape!=(b,8*h,8*w,3) or lc.shape!=(b,n,cond.shape[-1])
            or ic.shape!=(b,gh,gw,cond.shape[-1]) or not 1<=n<=self.max_layers):
            raise ValueError("inconsistent global student input")
        def norm(x):return x*mx.rsqrt(mx.mean(x*x,axis=-1,keepdims=True)+1e-6)
        yy,xx=mx.meshgrid(mx.linspace(-1,1,gh),mx.linspace(-1,1,gw),indexing='ij')
        pos=self.position(mx.stack([yy,xx],axis=-1))
        z=self.vision(vision)+self.image_context(norm(ic))+pos
        layer=self.text(norm(lc))+self.layer(mx.arange(n))[None]+self.count(mx.array([n]))
        z=z[:,:,:,None]+layer[:,None,None]
        ctx=self.text(norm(cond))
        q=self.q(z).reshape(b,gh*gw*n,self.heads,d//self.heads).transpose(0,2,1,3)
        k,v=[f(ctx).reshape(b,-1,self.heads,d//self.heads).transpose(0,2,1,3) for f in (self.k,self.v)]
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=(d//self.heads)**-.5)
        z=z+self.textout(y.transpose(0,2,1,3).reshape(b,gh,gw,n,d))
        for block in self.global_blocks:z=block(z)
        z=z.transpose(0,3,1,2,4).reshape(b*n,gh,gw,d)
        hidden=resize_grid(self.hidden_base(z),h,w)
        local=resize_grid(self.to_fine(z),h,w)+mx.broadcast_to(self.source(ref.transpose(0,2,3,1))[:,None],(b,n,h,w,self.fine)).reshape(b*n,h,w,self.fine)
        for block in self.local_blocks:local=block(local)
        out=subpixel(self.head(local),b,n,h,w,7)
        logits=out[...,6:]
        # Stop the color blend from artificially changing the alpha just to
        # reveal source colors. Alpha still receives its own and composite loss.
        t=mx.stop_gradient(transmittance(mx.sigmoid(logits)))
        hidden=mx.broadcast_to(hidden.reshape(b,n,h,w,1,1,3),(b,n,h,w,8,8,3)).transpose(0,1,2,4,3,5,6).reshape(b,n,h*8,w*8,3)
        generated=mx.sigmoid(hidden+out[...,3:6])
        visible=mx.clip(rgb[:,None]+out[...,:3],0,1)
        color=visible*t+generated*(1-t)
        return mx.concatenate([color,logits],axis=-1)


def global_loss_rgba(pred,target):
    base=loss_rgba(pred,target,calibrated=True)
    rgba=rgba_from_logits(pred)
    a=target[...,3:];pa=rgba[...,3:]
    t=transmittance(a);pt=transmittance(pa)
    va=a*t;pv=pa*pt
    # Compare visible and hidden alpha separately, normalized by actual
    # occupied area, with a floor to avoid exploding on tiny/empty regions.
    def region_l1(x,y):
        den=mx.maximum(mx.sum(y,axis=(2,3,4)),.01*y.shape[2]*y.shape[3])
        return mx.mean(mx.sum(mx.abs(x-y),axis=(2,3,4))/den)
    hidden=a*(1-t)
    err=mx.mean(mx.abs(rgba[...,:3]-target[...,:3]),axis=-1,keepdims=True)
    hidden_rgb=mx.mean(mx.sum(err*hidden,axis=(2,3,4))/mx.maximum(mx.sum(hidden,axis=(2,3,4)),1.))
    return base+.25*region_l1(pv,va)+.25*region_l1(pa*(1-pt),hidden)+hidden_rgb

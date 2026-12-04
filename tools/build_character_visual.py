"""Draw a contact sheet from a source and native aligned RGBA, without retouching."""
import argparse,hashlib,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
def font(n,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)
def panel(board,im,x,y,w,h,crop=False):
    im=im.convert('RGBA')
    if crop:
        bbox=im.getchannel('A').point(lambda a: 255 if a>=16 else 0).getbbox()
        if bbox:
            a,b,c,d=bbox
            im=im.crop((max(0,a-8),max(0,b-8),min(im.width,c+8),min(im.height,d+8)))
    scale=min((w-12)/im.width,(h-12)/im.height)
    im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS)
    bg=Image.new('RGBA',(w,h),'#2a3a49');d=ImageDraw.Draw(bg)
    for j in range(0,h,14):
        for i in range(0,w,14):
            if (i//14+j//14)%2==0:d.rectangle((i,j,i+13,j+13),fill='#364757')
    bg.alpha_composite(im,((w-im.width)//2,(h-im.height)//2))
    board.paste(bg.convert('RGB'),(x,y))
def build(source,run,labels,out):
    r=json.loads((run/'result.json').read_text())
    assert r['stage']=='generated_pending_visual_qa'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==r['input_sha256']
    files=sorted(run.glob('layer-*.png'))
    assert len(files)==len(labels)==r['num_layers']
    layers=[Image.open(f).convert('RGBA') for f in files]
    w,h=layers[0].size
    assert all(im.size==(w,h) for im in layers)
    comp=Image.new('RGBA',(w,h))
    for im in reversed(layers):comp.alpha_composite(im)
    assert comp.tobytes()==Image.open(run/'composite.png').convert('RGBA').tobytes()
    # Background is shown separately from the character parts.
    parts=layers[:-1];cols=4;rows=(len(parts)+cols-1)//cols
    W=1500;tilew=204;tileh=220;leftw=284;gap=12;top=112
    H=max(top+rows*(tileh+38),top+450)+86
    board=Image.new('RGB',(W,H),'#101923');d=ImageDraw.Draw(board)
    d.text((30,20),'One illustration. Independent RGBA layers.',fill='#f2f6fa',font=font(34,True))
    d.text((30,65),f'{w} × {h} native output · {r["num_layers"]} layers · BF16 · {r["steps"]} steps',fill='#b8c5d1',font=font(20))
    panel(board,Image.open(source),30,top,leftw,450)
    panel(board,comp,326,top,leftw,450)
    d.text((30,top+458),'Original',font=font(19,True),fill='#f2f6fa')
    d.text((326,top+458),'Recomposed',font=font(19,True),fill='#f2f6fa')
    for i,(im,name) in enumerate(zip(parts,labels[:-1])):
        x=626+(i%cols)*(tilew+gap);y=top+(i//cols)*(tileh+38)
        panel(board,im,x,y,tilew,tileh,crop=True)
        d.text((x,y+tileh+6),f'{i+1:02d}  {name}',font=font(16,True),fill='#f2f6fa')
    y=H-55
    d.text((30,y),'Native model outputs · part previews cropped to alpha ≥16 bounds (+ padding) · background layer not shown separately',font=font(17),fill='#b8c5d1')
    board.save(out,quality=95)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('run',type=Path);p.add_argument('output',type=Path)
    p.add_argument('labels',nargs='+');a=p.parse_args();build(a.source,a.run,a.labels,a.output)

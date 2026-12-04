"""Build README graphics directly from published native RGBA and measured data."""
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'gallery/performance'
OUT=ROOT/'docs/assets'
D=json.loads((P/'data.json').read_text())
BG='#101923'; FG='#f2f6fa'; MUTED='#b8c5d1'; GREEN='#49c4a5'; BLUE='#718499'
def font(n,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',n)
def put(draw,xy,s,n=18,color=FG,bold=False):
    draw.text(xy,s,fill=color,font=font(n,bold))
def image_panel(board,path,x,y,w,h):
    im=Image.open(path).convert('RGBA');im.thumbnail((w,h),Image.Resampling.LANCZOS)
    bg=Image.new('RGBA',(w,h),'#293847');g=ImageDraw.Draw(bg)
    for j in range(0,h,14):
        for i in range(0,w,14):
            if (i//14+j//14)%2==0:g.rectangle((i,j,i+13,j+13),fill='#354554')
    bg.alpha_composite(im,((w-im.width)//2,(h-im.height)//2));board.paste(bg.convert('RGB'),(x,y))
def build():
    r=next(x for x in D['full'] if x['id']=='greenhouse-shift3')
    s=next(x for x in D['full'] if x['id']=='greenhouse')
    board=Image.new('RGB',(1200,1000),BG);g=ImageDraw.Draw(board)
    put(g,(32,26),'Faster iterations, visible trade-offs',34,bold=True)
    put(g,(32,72),'Actual MLX outputs · M1 Max 32 GB · greenhouse / 608 × 416 / 3 layers',19,MUTED)
    for i,(key,title,col) in enumerate([('baseline','12-step reference',BLUE),('candidate','6-step candidate · shift 3',GREEN)]):
        x=32+i*584
        sec=r[key]['total_s']
        put(g,(x,118),title,23,bold=True)
        put(g,(x,151),f'{sec:.1f} s',30,col,True)
        g.rounded_rectangle((x,197,x+536,207),radius=5,fill='#283747')
        g.rounded_rectangle((x,197,x+536*sec/r['baseline']['total_s'],207),radius=5,fill=col)
        image_panel(board,P/'greenhouse-shift3'/f'{key}-composite.png',x,225,536,350)
        image_panel(board,P/'greenhouse-shift3'/f'{key}-layer-01.png',x,602,260,178)
        image_panel(board,P/'greenhouse-shift3'/f'{key}-layer-02.png',x+276,602,260,178)
        put(g,(x,788),'Foreground flowers',17,MUTED)
        put(g,(x+276,788),'Character',17,MUTED)
    put(g,(32,836),f"{r['baseline']['total_s']/r['candidate']['total_s']:.2f}× reference time ratio",30,GREEN,True)
    put(g,(32,880),f"Flower / character soft-alpha IoU: {r['alpha'][0]['soft']*100:.2f}% / {r['alpha'][1]['soft']*100:.2f}%",21)
    put(g,(32,916),'Conditions reused in both runs; separate runs, not a controlled repeated speed test.',17,MUTED)
    put(g,(32,943),'Optional approximate profile; hidden background detail can differ. Not a universal quality claim.',17,MUTED)
    board.save(OUT/'speed-quality.webp',quality=94)
    board=Image.new('RGB',(1200,746),BG);g=ImageDraw.Draw(board)
    put(g,(32,26),'Same output, much lower DiT memory',34,bold=True)
    put(g,(32,72),'BF16 · 12-step greenhouse · final latent and every RGBA layer bit-identical',19,MUTED)
    for i,(key,title,col) in enumerate([('baseline','Resident BF16',BLUE),('candidate','Streamed BF16',GREEN)]):
        x=32+i*584;v=s[key]['peak_gib']
        put(g,(x,117),title,23,bold=True);put(g,(x,151),f'{v:.2f} GiB',32,col,True)
        g.rounded_rectangle((x,198,x+536,209),radius=5,fill='#283747')
        g.rounded_rectangle((x,198,x+536*v/s['baseline']['peak_gib'],209),radius=5,fill=col)
        image_panel(board,P/'greenhouse'/f'{key}-composite.png',x,230,536,350)
    put(g,(32,611),'92.2% lower DiT peak · 0 differing output pixels',28,GREEN,True)
    put(g,(32,655),'Same seed and conditions; full generation outputs match.',19)
    put(g,(32,688),'Stage peak, not total system RAM. No DiT quantization, no reduced-step sampling.',17,MUTED)
    board.save(OUT/'exact-quality.webp',quality=94)
if __name__=='__main__':build()

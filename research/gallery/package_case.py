"""Package verified native inference, never silently enhance raw layer pixels."""
import argparse, hashlib, json, shutil, zipfile, io
from xml.etree import ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_ora(path,files,names,size,merged):
 w,h=size
 root=ET.Element('image',{'w':str(w),'h':str(h),'name':'Ming layers','version':'0.0.3'})
 stack=ET.SubElement(root,'stack')
 with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
  z.writestr('mimetype','image/openraster',compress_type=zipfile.ZIP_STORED)
  for i,(f,name) in enumerate(zip(files,names)):
   src=f'data/layer{i:02d}.png'
   ET.SubElement(stack,'layer',{'name':name,'src':src,'opacity':'1.0','visibility':'visible','composite-op':'svg:src-over','x':'0','y':'0'})
   z.write(f,src)
  z.writestr('stack.xml',ET.tostring(root,encoding='utf-8',xml_declaration=True))
  buf=io.BytesIO();merged.save(buf,format='PNG');z.writestr('mergedimage.png',buf.getvalue())
  thumb=merged.copy();thumb.thumbnail((256,256),Image.Resampling.LANCZOS)
  buf=io.BytesIO();thumb.save(buf,format='PNG');z.writestr('Thumbnails/thumbnail.png',buf.getvalue())
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  assert z.infolist()[0].filename=='mimetype' and z.infolist()[0].compress_type==zipfile.ZIP_STORED
  root=ET.fromstring(z.read('stack.xml'))
  assert (int(root.attrib['w']),int(root.attrib['h']))==size
  nodes=list(root.find('stack'))
  assert [n.attrib['name'] for n in nodes]==names
  for n,f in zip(nodes,files):
   assert z.read(n.attrib['src'])==f.read_bytes()
  restored=Image.new('RGBA',size)
  for n in reversed(nodes):restored.alpha_composite(Image.open(io.BytesIO(z.read(n.attrib['src']))).convert('RGBA'))
  assert restored.tobytes()==Image.open(io.BytesIO(z.read('mergedimage.png'))).convert('RGBA').tobytes()==merged.tobytes()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('id');p.add_argument('source',type=Path);p.add_argument('run',type=Path);p.add_argument('review',type=Path)
 a=p.parse_args()
 r=json.loads((a.run/'result.json').read_text());review=json.loads(a.review.read_text())
 assert r['stage']=='generated_pending_visual_qa'
 assert sha(a.source)==r['input_sha256']
 assert review['status']=='reviewed' and len(review['layers'])==r['num_layers']
 assert review['purpose'].strip() and review['timing'].strip()
 assert review['findings'] and all(all(f[k].strip() for k in ('item','result','detail')) for f in review['findings'])
 if 'boxes' in review:
  assert len(review['boxes'])==r['num_layers']-1
  assert all(len(b)==4 and 0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000 for b in review['boxes'])
 if 'pivots' in review:
  assert len(review['pivots'])==r['num_layers']
  assert all(v is None or (len(v)==2 and all(0<=x<=1 for x in v)) for v in review['pivots'])
 for op in review['operations']:
  assert all(0<=i<r['num_layers'] for i in op.get('hide',[]))
  assert all(0<=i<r['num_layers'] and abs(angle)<=60 and review['pivots'][i] is not None for i,angle in op.get('rotate',[]))
  assert 0<=op.get('margin',0)<=.5
  assert -1<=op.get('camera',0)<=1
 files=sorted(a.run.glob('layer-*.png'));assert len(files)==r['num_layers']
 im=[Image.open(f).convert('RGBA') for f in files]
 assert all(i.size==im[0].size for i in im)
 w,h=im[0].size
 d=ROOT/'gallery/cases'/a.id;d.mkdir(parents=True,exist_ok=True)
 # Keep actual native layers byte-for-byte; original PNG retained.
 shutil.copy2(a.source,d/'original.png')
 for f in files:shutil.copy2(f,d/f.name)
 for f in files:assert sha(f)==sha(d/f.name)
 shutil.copy2(a.run/'composite.png',d/'composite.png')
 shutil.copy2(a.run/'result.json',d/'result.json')
 comp=Image.new('RGBA',(w,h))
 for i in reversed(im):comp.alpha_composite(i)
 orig=Image.open(a.source).convert('RGB').resize((w,h),Image.Resampling.LANCZOS)
 compwhite=Image.new('RGBA',(w,h),'white');compwhite.alpha_composite(comp)
 mae=float(np.abs(np.array(orig,dtype=np.float32)-np.array(compwhite.convert('RGB'),dtype=np.float32)).mean())
 write_ora(d/'layers.ora',files,review['layers'],(w,h),comp)
 review.update(id=a.id,ora='layers.ora',width=w,height=h,mae=mae,source_sha256=r['input_sha256'],seconds=r['total_s'],peak=r['dit_peak_gib'],num_layers=r['num_layers'],seed=r['seed'],steps=r['steps'],files=[f.name for f in files],alpha=[dict(nonzero=float((np.asarray(i)[...,3]>0).mean()),opaque=float((np.asarray(i)[...,3]>=254).mean())) for i in im])
 (d/'case.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
 with zipfile.ZipFile(d/'layers.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
  for f in files:z.write(d/f.name,f.name)
  z.write(d/'result.json','result.json')
  z.write(d/'case.json','case.json')
 with zipfile.ZipFile(d/'layers.zip') as z:assert z.testzip() is None
 # Original gallery cards use a lightweight thumbnail, not a substitute for full original.
 thumb=Image.open(a.source).convert('RGB');thumb.thumbnail((800,800),Image.Resampling.LANCZOS);thumb.save(d/'cover.webp',quality=90)
 print(a.id,mae,w,h,'bytes',sum(f.stat().st_size for f in d.iterdir()))
if __name__=='__main__':main()

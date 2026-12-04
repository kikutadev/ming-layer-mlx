"""Import a bounded, pinned Apache-2.0 PrismLayersPro shard.

Dataset raw assets stay local; every sample uses the same placement/order rule,
and its recompose must agree with the supplied flattened image.
"""
import argparse,hashlib,io,json,re
from pathlib import Path
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

REPO='artplus/PrismLayersPro'
REV='f23130f6f1707f7f435910b9c13920c53e331652'
FILE='data/anime-00000-of-00007.parquet'

def image(value):
    return Image.open(io.BytesIO(value['bytes'])).convert('RGBA')

def align(row):
    whole,base=image(row['whole_image']),image(row['base_image'])
    if whole.size!=base.size:raise ValueError('canvas mismatch')
    layers=[];captions=[]
    for i in range(row['layer_count']):
        k=f'layer_{i:02d}';x,y,x1,y1=row[k+'_box'];w,h=row[k+'_width_dst'],row[k+'_height_dst']
        if (x1-x,y1-y)!=(w,h) or not (0<=x<x1<=whole.width and 0<=y<y1<=whole.height):
            raise ValueError('invalid placement')
        rgba=image(row[k]).resize((w,h),Image.Resampling.LANCZOS)
        layer=Image.new('RGBA',whole.size);layer.alpha_composite(rgba,(x,y))
        layers.append(layer);captions.append(' '.join(row[k+'_caption'].split()))
    # The source dataset places layer_00 first on top of the base.
    comp=base.copy()
    for l in layers:comp.alpha_composite(l)
    error=float(np.abs(np.asarray(comp,dtype=np.float32)-np.asarray(whole,dtype=np.float32)).mean())
    return whole,[*reversed(layers),base],[*reversed(captions),' '.join(row['base_caption'].split())],error

def main():
    p=argparse.ArgumentParser();p.add_argument('shard',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--limit',type=int,default=32);p.add_argument('--max-layers',type=int,default=10);a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=False)
    root=Path.cwd();entries=[];rejected=[]
    for batch in pq.ParquetFile(a.shard).iter_batches(batch_size=2):
        for row in batch.to_pylist():
            sid=row['id']
            if not re.fullmatch(r'[A-Za-z0-9_-]+',sid):raise ValueError('invalid id')
            n=row['layer_count']+1
            if not 2<=n<=a.max_layers:continue
            try:whole,layers,captions,error=align(row)
            except (ValueError,TypeError,KeyError) as exc:rejected.append(dict(id=sid,reason=str(exc)));continue
            if error>2.0:
                rejected.append(dict(id=sid,reason='source mismatch',mae=error));continue
            case='prism-'+sid;d=a.out/case;d.mkdir()
            # Keep original source for frozen feature extraction; use 512 targets
            # for the first pilot. Full-resolution layer geometry remains in shard.
            if whole.size!=(1024,1024):raise ValueError('unexpected source aspect')
            whole.save(d/'original.png')
            for i,l in enumerate(layers,1):
                l.resize((512,512),Image.Resampling.LANCZOS).save(d/f'layer-{i:02d}.png')
            prompt=f'Decompose this image into {n} aligned RGBA layers, front to back. Preserve all original positions, details and transparency. Complete occluded portions naturally.\n'
            prompt+='\n'.join(f'Layer {i}: {caption}' for i,caption in enumerate(captions,1))
            digest=hashlib.sha256((d/'original.png').read_bytes()).hexdigest()
            fold='heldout' if int(digest[:8],16)%5==0 else 'train'
            entries.append(dict(case=case,source=str((d/'original.png').relative_to(root)),run=str(d.relative_to(root)),source_sha256=digest,layers=n,bucket=[512,512],prompt=prompt,fold=fold,source_dataset=REPO,revision=REV,license='apache-2.0',source_id=sid,source_composite_rgba_mae=error))
            print(case,n,fold,round(error,3),flush=True)
            if len(entries)>=a.limit:break
        if len(entries)>=a.limit:break
    if not entries:raise RuntimeError('no valid samples')
    assert len({x['source_sha256'] for x in entries})==len(entries)
    manifest=dict(scope='Pinned PrismLayersPro synthetic design sources; actual placed RGBA targets; 512 pilot only. Separate source-hash development split.',repo=REPO,revision=REV,shard=FILE,shard_sha256=hashlib.file_digest(a.shard.open('rb'),'sha256').hexdigest(),entries=entries,rejected=rejected)
    (a.out/'index.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('accepted',len(entries),'rejected',len(rejected),flush=True)

if __name__=='__main__':main()

"""Fetch exact safetensors byte ranges from the pinned official checkpoint.
Repack selected tensors without numerical conversion; verify HTTP Content-Range and size.
Chunk files are resumable and discarded after a successful repack.
"""
import argparse, concurrent.futures, json, os, shutil, struct, subprocess, tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL="inclusionAI/Ming-Image-0.2-Design-Layer"
REV="8cee63bf56703672f8a3a3b0a92fb34b9424d1ec"
BASE=f"https://huggingface.co/{MODEL}/resolve/{REV}"
CHUNK=128<<20

def fetch_range(name,start,end,path):
    path=Path(path)
    if path.exists() and path.stat().st_size==end-start+1:
        return path
    temp=path.with_suffix(path.suffix+".partial")
    header=temp.with_suffix(".headers")
    url=f"{BASE}/{name}?download=true&segment={start}-{end}"
    subprocess.run(["curl","-fsSL","--retry","2","--retry-delay","1","--connect-timeout","12","--max-time","90","--range",f"{start}-{end}","-D",str(header),url,"-o",str(temp)],check=True)
    info=header.read_text().lower().splitlines()
    assert any(s.startswith(f"content-range: bytes {start}-{end}/") for s in info), (name,start,end)
    assert temp.stat().st_size==end-start+1
    temp.replace(path);header.unlink()
    return path

def extract(component,prefixes,out,workers=6):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    work=out.parent/(out.stem+"-chunks");work.mkdir(exist_ok=True)
    indexname="diffusion_pytorch_model.safetensors.index.json" if component=="transformer" else "model.safetensors.index.json"
    index=json.loads((ROOT/"research/config"/component/indexname).read_text())["weight_map"]
    selected={k:v for k,v in index.items() if any(k.startswith(p) for p in prefixes)}
    if not selected:raise ValueError("no matching tensors")
    metadata={};pieces=[]
    for shard in sorted(set(selected.values())):
        filename=f"{component}/{shard}"
        pre=fetch_range(filename,0,7,work/(shard+".len"))
        n=struct.unpack("<Q",pre.read_bytes())[0]
        if n>64<<20:raise ValueError("invalid safetensors header length")
        hdr=json.loads(fetch_range(filename,8,7+n,work/(shard+".json")).read_bytes())
        keys=sorted((k for k,v in selected.items() if v==shard),key=lambda k:hdr[k]["data_offsets"][0])
        # Merge contiguous tensors only (never fetch unrelated large tensors).
        spans=[]
        for k in keys:
            a,b=hdr[k]["data_offsets"]
            if spans and a==spans[-1][1]:
                spans[-1][1]=b;spans[-1][2].append(k)
            else:spans.append([a,b,[k]])
        for a,b,ks in spans:
            for k in ks:metadata[k]=hdr[k]
            for start in range(a,b,CHUNK):
                end=min(b,start+CHUNK)
                p=work/f"{shard}.{start}-{end}.bin"
                pieces.append((filename,8+n+start,8+n+end-1,p))
    total=sum(e-s+1 for _,s,e,_ in pieces)
    print(f"{len(selected)} tensors / {total/2**30:.3f} GiB / {len(pieces)} ranges",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda args:fetch_range(*args),pieces))
    offset=0
    for k,v in metadata.items():
        a,b=v["data_offsets"];v["data_offsets"]=[offset,offset+b-a];offset+=b-a
    assert offset==total
    encoded=json.dumps(metadata,separators=(",",":")).encode()
    encoded+=b" "*((-len(encoded))%8)
    temp=out.with_suffix(".partial")
    with temp.open("wb") as f:
        f.write(struct.pack("<Q",len(encoded)));f.write(encoded)
        for _,_,_,p in pieces:
            with p.open("rb") as source:shutil.copyfileobj(source,f,8<<20)
    temp.replace(out)
    shutil.rmtree(work)
    print(out,out.stat().st_size,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("component");p.add_argument("out",type=Path);p.add_argument("prefix",nargs="+");p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    extract(a.component,a.prefix,a.out,a.workers)

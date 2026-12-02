"""Resumable downloads of pinned checkpoint artifacts, with full SHA-256 verification."""
import argparse, concurrent.futures, hashlib, json, subprocess, os, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def sha256(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def ranged(entry,p,url,workers=5):
    # Parallel segments only for the large single DiT file. Keep each completed segment resumable.
    size=entry["size"]; chunk=512<<20; d=p.parent/(p.stem+"-chunks");d.mkdir(exist_ok=True)
    spans=[(a,min(a+chunk,size)-1,d/f"{a:012d}.bin") for a in range(0,size,chunk)]
    def part(span):
        a,b,target=span
        if target.exists() and target.stat().st_size==b-a+1:return
        tmp=target.with_suffix(".partial");hdr=target.with_suffix(".headers")
        subprocess.run(["curl","-fsSL","--retry","3","--connect-timeout","12","--max-time","240","--range",f"{a}-{b}","-D",str(hdr),url+f"?download=true&segment={a}-{b}","-o",str(tmp)],check=True)
        assert any(line.lower().startswith(f"content-range: bytes {a}-{b}/") for line in hdr.read_text().splitlines())
        assert tmp.stat().st_size==b-a+1
        tmp.replace(target);hdr.unlink();print("segment",p.name,a,b,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(part,spans))
    tmp=p.with_suffix(p.suffix+".partial")
    with tmp.open("wb") as f:
        for a,b,source in spans:
            with source.open("rb") as r:shutil.copyfileobj(r,f,8<<20)
    if tmp.stat().st_size!=size or sha256(tmp)!=entry["sha256"]:raise RuntimeError("DiT hash mismatch")
    tmp.replace(p);shutil.rmtree(d);print("verified",p.name,flush=True)

def fetch(entry):
    p=ROOT/entry["local"];p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        if p.stat().st_size==entry["size"] and sha256(p)==entry["sha256"]:
            print("verified existing",p.name,flush=True);return
        raise RuntimeError(f"unexpected existing file {p}")
    tmp=p.with_suffix(p.suffix+".partial")
    url=f'https://huggingface.co/{entry["repo"]}/resolve/{entry["revision"]}/{entry["file"]}'
    if entry["group"]=="dit" and not tmp.exists():
        return ranged(entry,p,url)
    if not tmp.exists() or tmp.stat().st_size<entry["size"]:
        subprocess.run(["curl","-fLsS","--retry","3","--retry-delay","1","--connect-timeout","12","--max-time","900","-C","-","-o",str(tmp),url],check=True)
    if tmp.stat().st_size!=entry["size"] or sha256(tmp)!=entry["sha256"]:
        raise RuntimeError(f"checkpoint hash/size mismatch: {tmp}")
    tmp.replace(p)
    print("verified",p.name,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--groups",default="official,llm,dit");parser.add_argument("--workers",type=int,default=4);args=parser.parse_args()
    entries=[x for x in json.loads((ROOT/"research/checkpoint-manifest.json").read_text()) if x["group"] in args.groups.split(",")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fetch,entries))

"""Compare the actual condition encoder in fresh processes on diverse source images.
Mac process lifetime physical footprint is kernel accounting, distinct from MLX
active allocations and system-wide RAM. OS file cache is not forcibly purged.
"""
import argparse, ctypes, hashlib, json, os, platform, resource, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
A=Path('research/upstream/assets')
L=Path('../living-illustration/assets')
CASES={
 'cafe':(L/'original.png',Path('research/prompts/cafe-3.txt'),3),
 'greenhouse':(L/'greenhouse/original.png',Path('research/prompts/greenhouse-3.txt'),3),
 'poster':(A/'layer_samples/christmas_poster_input.png',A/'layer_samples/christmas_poster_prompt.txt',6),
 'bbox':(A/'layer_samples/bbox_input.png',A/'layer_samples/bbox_prompt.txt',6),
 'rigging':(A/'layer_samples/rigging_input.png',A/'layer_samples/rigging_prompt.txt',11),
 'rgba':(A/'t2i_samples/transparent_rgba/02_tabby_cat.webp','Decompose this image into 2 layers with the following specifications:\n\nNumber of layers: 2\nLayer 1: The complete cat, including fine fur, ears and whiskers. Preserve the transparent boundary.\nLayer 2: The remaining background, preserving transparency.',2),
 'portrait':(A/'t2i_samples/14_chai_vendor_portrait.webp','Decompose this image into 2 layers with the following specifications:\n\nNumber of layers: 2\nLayer 1: The complete person. Preserve face, hands, and clothing.\nLayer 2: The remaining background.',2),
}
def case(name):
    p,t,n=CASES[name]
    return p,t.read_text().strip() if isinstance(t,Path) else t,n

def machine():
    return dict(platform=platform.platform(),
        chip=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
        physical_ram_gib=int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True))/2**30)

def process_memory():
    # sys/resource.h rusage_info_v4, UUID then 35 uint64_t fields.
    class RUsage(ctypes.Structure):
        _fields_=[('uuid',ctypes.c_uint8*16),('values',ctypes.c_uint64*35)]
    lib=ctypes.CDLL('/usr/lib/libproc.dylib',use_errno=True)
    f=lib.proc_pid_rusage;f.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p];f.restype=ctypes.c_int
    buf=RUsage()
    if f(os.getpid(),4,ctypes.byref(buf))!=0:
        raise OSError(ctypes.get_errno(),'proc_pid_rusage')
    v=buf.values
    return dict(physical_footprint_gib=v[7]/2**30,lifetime_peak_footprint_gib=v[28]/2**30,
        maxrss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30,
        disk_read_gib=v[16]/2**30,pageins=int(v[4]))

def worker(name,mode):
    import mlx.core as mx
    import numpy as np
    from PIL import Image
    from ming_layer.pipeline import encode_image
    p,prompt,n=case(name)
    im=Image.open(p);r={}
    mx.set_cache_limit(256<<20)
    before=process_memory();start=time.monotonic()
    a,b=encode_image(im,prompt,report=r,stream_llm=mode=='stream',stream_connector=mode=='stream')
    mx.eval(a,b)
    out=dict(case=name,mode=mode,image_size=list(im.size),image_mode=im.mode,layers=n,
        image_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),mlx_version=mx.__version__,
        elapsed_s=time.monotonic()-start,stages=r,process=process_memory(),before=before,conditions={})
    for k,x in [('cond',a),('cond2',b)]:
        q=np.array(x.astype(mx.float32))
        out['conditions'][k]=dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(q.tobytes()).hexdigest(),finite=bool(np.isfinite(q).all()))
    print('RESULT '+json.dumps(out),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',nargs=2);p.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES))
    p.add_argument('--repeats',type=int,default=2);p.add_argument('--report',type=Path)
    a=p.parse_args()
    if a.worker:return worker(*a.worker)
    if a.report is None:raise ValueError('report required')
    result=dict(scope='fresh sequential processes; same source and prompt; OS cache not flushed; no controlled cold disk comparison',host=machine(),runs=[],failures=[])
    def record():
        t=a.report.with_suffix('.new.json');t.write_text(json.dumps(result,indent=2)+'\n');t.replace(a.report)
    for rep in range(a.repeats):
        for index,name in enumerate(a.cases):
            modes=['resident','stream'] if (rep+index)%2==0 else ['stream','resident']
            for mode in modes:
                print('START',rep,name,mode,flush=True)
                proc=subprocess.run([sys.executable,__file__,'--worker',name,mode],capture_output=True,text=True)
                lines=[l[7:] for l in proc.stdout.splitlines() if l.startswith('RESULT ')]
                if proc.returncode or len(lines)!=1:
                    result['failures'].append(dict(case=name,mode=mode,rep=rep,returncode=proc.returncode,stderr=proc.stderr[-4000:],stdout=proc.stdout[-1000:]))
                    record();print('FAIL',name,mode,proc.returncode,flush=True);continue
                row=json.loads(lines[0]);row['rep']=rep;result['runs'].append(row);record()
                print('DONE',name,mode,'s',round(row['elapsed_s'],2),'footprint',round(row['process']['lifetime_peak_footprint_gib'],3),'MLX',round(row['stages']['llm_peak_gib'],3),flush=True)
    for name in a.cases:
        rows=[r for r in result['runs'] if r['case']==name]
        result.setdefault('exact',{})[name]=len(rows)==a.repeats*2 and all(r['conditions']==rows[0]['conditions'] for r in rows)
    record()
if __name__=='__main__':main()

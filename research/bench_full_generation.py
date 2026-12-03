"""Real full RGBA generation, with optional matched baseline comparison.
Run one profile per fresh process; no concurrent GPU workloads.
"""
import argparse, json, os, sys, time, subprocess
from pathlib import Path
from bench_encoder_matrix import case,process_memory
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
PROFILES={
    "resident": {},
    "stream_all": dict(stream_dit=True,stream_refiners=True,ffn_chunk=2048,vae_eval_resnets=True),
    "cache": dict(block_cache_threshold=.18,block_cache_max_hits=1,cfg_batch=True,
                  fused_projections=True,trim_last_block=True,eval_interval=2),
    "guarded_cache": dict(block_cache_threshold=.18,block_cache_max_hits=1,cfg_batch=True,
                  fused_projections=True,trim_last_block=True,eval_interval=2,block_cache_frame_guard=True),
    "stream_guarded_cache": dict(stream_dit=True,stream_refiners=True,ffn_chunk=2048,vae_eval_resnets=True,
                         block_cache_threshold=.18,block_cache_max_hits=1,
                         block_cache_frame_guard=True),
    "stream_ab2": dict(stream_dit=True,stream_refiners=True,ffn_chunk=2048,vae_eval_resnets=True,solver="ab2"),
    "resident_guarded2": dict(fused_projections=True,packed_qkv=True,cfg_batch=True,
                         trim_last_block=True,eval_interval=2,ffn_chunk=2048,
                         block_cache_threshold=.18,block_cache_max_hits=2,
                         block_cache_frame_guard=True),
    "stream_cache": dict(stream_dit=True,stream_refiners=True,ffn_chunk=2048,vae_eval_resnets=True,
                         block_cache_threshold=.18,block_cache_max_hits=1,cfg_batch=True,
                         fused_projections=True,trim_last_block=True,eval_interval=2),
}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--case',required=True,help='Encoder matrix case or gallery case ID')
    p.add_argument('--profile',choices=list(PROFILES),required=True)
    p.add_argument('--resolution',choices=[512,1024],type=int,default=512)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--cfg',type=float,default=2.)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--conditions',type=Path)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if a.report.exists():raise FileExistsError(str(a.report))
    from ming_layer.pipeline import run
    if (ROOT/'gallery/cases'/a.case/'case.json').is_file():
        base=ROOT/'gallery/cases'/a.case
        m=json.loads((base/'result.json').read_text())
        image,prompt,n=base/'original.png',m['prompt'],m['num_layers']
        import hashlib
        if hashlib.sha256(image.read_bytes()).hexdigest()!=m['input_sha256']:
            raise ValueError('gallery source provenance mismatch')
    else:
        image,prompt,n=case(a.case)
    start=time.monotonic()
    result=run(image,prompt,a.out,num_layers=n,steps=a.steps,cfg=a.cfg,seed=a.seed,
               resolution=a.resolution,from_conditions=a.conditions,**PROFILES[a.profile])
    r=dict(case=a.case,profile=a.profile,scope='full generated RGBA; fresh process, physical footprint includes all executed stages; condition reuse reported separately',
           conditions_reused=bool(a.conditions),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),elapsed_s=time.monotonic()-start,process=process_memory(),result=result)
    a.report.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print('FULL_RESULT '+json.dumps(r),flush=True)
if __name__=='__main__':main()

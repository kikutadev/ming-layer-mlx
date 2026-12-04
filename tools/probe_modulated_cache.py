"""Compare time-gate-aware residual reuse on genuine adjacent Ming steps."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from PIL import Image
from ming_layer.token_cache import signature,select_reuse
from tools.quick_validate import sha,policy_metrics,Captured


def reconstruct(x,a,f,ga,gf):
    # Preserve two distinct BF16 rounding/addition boundaries of the block.
    return (x+a*ga)+f*gf


def compare(x0,y0,a0,f0,x1,y1,ga1,gf1,frame,total):
    n=x1.shape[1]
    prior=(y0.astype(mx.float32)-x0.astype(mx.float32)).astype(x0.dtype)
    static=(x1.astype(mx.float32)+prior.astype(mx.float32)).astype(x1.dtype)
    gated=reconstruct(x1,a0,f0,ga1,gf1)
    s0,s1=signature(x0,n),signature(x1,n)
    scores=mx.mean(mx.abs(s1-s0),axis=-1)/mx.maximum(mx.mean(mx.abs(s0),axis=-1),1e-6)
    true=y1.astype(mx.float32)
    power=mx.sum(true**2,axis=-1)
    update=mx.sum((true-x1.astype(mx.float32))**2,axis=-1)
    errors=[mx.sum((p.astype(mx.float32)-true)**2,axis=-1) for p in (static,gated)]
    mx.eval(scores,power,update,*errors)
    common=[np.asarray(v[0],dtype=np.float64) for v in (scores,power,update)]
    rows=[]
    for fraction in (.5,.75,.9):
        for threshold in (.025,.05,.1):
            ix=select_reuse(common[0],frame,fraction,threshold)
            row=dict(fraction=fraction,threshold=threshold)
            for key,err in zip(('static','gated'),errors):
                data=(common[0],np.asarray(err[0],dtype=np.float64),common[1],common[2])
                row[key]=policy_metrics(data,frame,total,fraction,threshold,indices=ix)
            rows.append(row)
    return rows


def run(source,baseline,out):
    from ming_layer.pipeline import load_dit,reference_latent,config
    from ming_layer.sampling import sample
    r=json.loads((baseline/'result.json').read_text())
    assert sha(source)==r['input_sha256'] and r['stage']=='generated_pending_visual_qa'
    o=r['optimization']
    assert not any(o.get(k) for k in ('dit_bits','fp16_attention','fp16_projections','token_reuse_fraction','block_cache_threshold','grouped_cache_threshold','cfg_batch','trim_last_block'))
    cond,meta=mx.load(str(baseline/'conditions.safetensors'),return_metadata=True)
    assert meta['input_sha256']==r['input_sha256'] and meta['prompt']==r['prompt']
    mx.set_cache_limit(256<<20)
    start=time.perf_counter()
    ref=reference_latent(Image.open(source),tuple(r['bucket']))
    d=load_dit(fused=True,packed_qkv=True,ffn_chunk=2048)
    d._stream_joint_count=len(d.layers)
    def orig():
        yield from d.layers
    blocks={0,d._stream_joint_count//2,d._stream_joint_count-1}
    frame=(ref.shape[-2]//d.patch)*(ref.shape[-1]//d.patch);n=(r['num_layers']+1)*frame
    history={};rows=[];step=1
    class Observe:
        def __init__(self,b,i):self.b=b;self.i=i;self.branch=0
        def __call__(self,x,mask,cos,sin,ad,**kw):
            y,(a,f,ga,gf)=self.b(x,mask,cos,sin,ad,capture_components=True,**kw)
            mx.eval(y,a,f,ga,gf)
            k=(self.i,self.branch);self.branch+=1
            xx,yy,aa,ff=[mx.contiguous(z[:,:n]) for z in (x,y,a,f)]
            if step==1:
                mx.eval(xx,yy,aa,ff)
                history[k]=tuple(np.array(z.view(mx.uint16),copy=True) for z in (xx,yy,aa,ff))
            else:
                old=tuple(mx.array(z).view(mx.bfloat16) for z in history.pop(k))
                res=compare(*old,xx,yy,ga,gf,frame,x.shape[1])
                rows.append(dict(block=k[0],branch=k[1],policies=res))
                print(k,[(v['fraction'],v['threshold'],round(v['static']['worst_frame_update_rmse'],4),round(v['gated']['worst_frame_update_rmse'],4)) for v in res],flush=True)
            return y
    def stream():
        g=orig()
        try:
            for i,b in enumerate(g):yield Observe(b,i) if i in blocks else b
        finally:g.close()
    d._stream_joint=stream
    def callback(i,z):
        nonlocal step
        print('step',i,'seconds',time.perf_counter()-start,flush=True)
        if i==2:raise Captured()
        step=i+1
    try:sample(d,config('scheduler/scheduler_config.json'),ref,cond['cond'],cond['cond2'],num_layers=r['num_layers'],steps=r['steps'],cfg=r['cfg'],seed=r['seed'],callback=callback)
    except Captured:pass
    assert len(rows)==6 and not history
    summary=[]
    for j,p in enumerate(rows[0]['policies']):
        record={k:p[k] for k in ('fraction','threshold')}
        for name in ('static','gated'):
            rr=[x['policies'][j][name] for x in rows]
            record[name]=dict(reuse_fraction=sum(x['reused'] for x in rr)/sum(x['total'] for x in rr),worst_frame_update_rmse=max(x['worst_frame_update_rmse'] for x in rr),worst_frame_output_rmse=max(x['worst_frame_output_rmse'] for x in rr))
        summary.append(record)
    result=dict(scope='Exact adjacent steps 1/2, three native joint blocks, both CFG branches; same selected rows, no propagated quality claim',capture_s=time.perf_counter()-start,source_sha256=r['input_sha256'],conditions_sha256=sha(baseline/'conditions.safetensors'),rows=rows,summary=summary,trace_mode='resident_fused_bf16_ffn_chunk2048',component_cache_bytes_per_row=2*3840*2,ordinary_residual_bytes_per_row=3840*2)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('baseline',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.source,a.baseline,a.out)

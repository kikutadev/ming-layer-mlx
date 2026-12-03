"""Staged Ming-Image-0.2-Design-Layer MLX inference. No torch at runtime."""
import argparse, gc, hashlib, json, re, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from PIL import Image
from .vision import VisionEncoder,preprocess
from .llm import BailingLLM,t_scale_rope_index
from .connector import Conditioner
from .quantize import quantize_module
from .dit import DiT
from .sampling import sample
from .vae_weights import load_vae

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'research/config'
WEIGHTS=ROOT/'weights'
SYSTEM="<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>"
USER="<role>HUMAN</role>"
ASSISTANT="<role>ASSISTANT</role>"
EOS="<|role_end|>"

def config(name):return json.loads((CONFIG/name).read_text())
def release():gc.collect();mx.clear_cache()
def bucket(h,w,resolution):
    sizes=config('buckets.json')[str(resolution)]
    return tuple(sizes[min(sizes,key=lambda r:abs(float(r)-h/w))])
def build_inputs(tokenizer,prompt,grid,cfg,scales):
    patch,start,end=(cfg[k] for k in ('image_patch_token','image_start_token','image_end_token'))
    n=int(np.prod(grid)//cfg['spatial_merge_size']**2)
    # Tokenize the actual upstream expanded string, preserving newline and special-token adjacency.
    text=SYSTEM+USER+'<image>'+'<imagePatch>'*n+'</image>\n'+prompt+EOS+ASSISTANT
    ids=np.array(tokenizer.encode(text,add_special_tokens=False).ids,dtype=np.int64)
    input_rows=np.flatnonzero(ids==patch)
    if len(input_rows)!=n:raise ValueError("prompt contains unexpected image tokens")
    extra=[];grids=[grid]
    for s in scales:
        extra.extend([start]+[patch]*(s*s)+[end])
        grids.append((1,2,s*s*2))
    full=np.concatenate([ids,np.array(extra,dtype=np.int64)])
    rows=np.flatnonzero(full==patch)
    if len(rows)!=n+sum(s*s for s in scales):raise ValueError("wrong image/query token count")
    pos=t_scale_rope_index(full,cfg,grids)
    return full,pos,rows,rows[-scales[-1]**2:],len(ids)

def load_llm(cfg,weights=WEIGHTS):
    model=BailingLLM(cfg);quantize_module(model,'llm',8,64)
    w={}
    files=sorted((weights/'llm').glob('llm-q8-*.safetensors'))
    if len(files)!=4:raise FileNotFoundError('four verified LLM Q8 shards required')
    for f in files:
        d=mx.load(str(f))
        if set(w)&set(d):raise ValueError("duplicate LLM weights")
        w.update(d)
    model.load_weights(list(w.items()),strict=True)
    mx.eval(model.parameters())
    return model

def load_mlp(weights=WEIGHTS):
    out={}
    for k,v in mx.load(str(weights/'official/model.safetensors')).items():
        if k.startswith('query_tokens_dict.'):k='query_tokens.'+k.split('.',1)[1]
        elif not k.startswith(('proj_in.','proj_out.','proj_directvlm.')):raise KeyError(k)
        out[k]=v.astype(mx.bfloat16)
    mx.eval(out)
    return out

def load_conditioner(llm_cfg,mlp_cfg,weights=WEIGHTS):
    model=Conditioner(llm_cfg['hidden_size'],config('connector/config.json'),mlp_cfg)
    w=load_mlp(weights)
    files=sorted((weights/'official').glob('model-*-of-*.safetensors'))
    if len(files)!=2:raise FileNotFoundError('two verified official Layer connector shards required')
    for f in files:
        data=mx.load(str(f))
        for k,v in data.items():
            if k in ('lm_head.weight','model.embed_tokens.weight'):continue
            if not k.startswith('model.'):raise KeyError(k)
            w['connector.'+k[6:]]=v.astype(mx.bfloat16)
        # Materialize conversions per source shard to avoid simultaneously retaining fp32 weights.
        mx.eval(w);del data;release()
    model.load_weights(list(w.items()),strict=True)
    mx.eval(model.parameters());return model

def encode_hidden(image,prompt,weights=WEIGHTS,report=None):
    from tokenizers import Tokenizer
    report={} if report is None else report
    mm=config('mllm/config.json');lc=mm['llm_config'];mc=config('mlp/config.json')
    pc=config('mllm/preprocessor_config.json')
    mx.reset_peak_memory();t=time.monotonic()
    v=VisionEncoder.load(weights/'vision.safetensors',mm)
    x,g=preprocess(image,pc);image_embeds=v(mx.array(x),g);mx.eval(image_embeds)
    del v;release()
    report['vision_s']=time.monotonic()-t;report['vision_peak_gib']=mx.get_peak_memory()/2**30
    print('vision',image_embeds.shape,report['vision_s'],flush=True)
    scales=mc['img_gen_scales']
    tok=Tokenizer.from_file(str(weights/'official/tokenizer.json'))
    ids,pos,rows,gen_rows,n_text=build_inputs(tok,prompt,g,lc,scales)
    mw=load_mlp(weights)
    queries=mx.concatenate([mw[f'query_tokens.{s}x{s}'] for s in scales],axis=0)
    mx.eval(queries);del mw;release()
    mx.reset_peak_memory();t=time.monotonic()
    llm=load_llm(lc,weights)
    emb=llm.word_embeddings(mx.array(ids)[None])
    replacement=mx.concatenate([image_embeds,queries],axis=0).astype(emb.dtype)
    emb=emb.at[0,mx.array(rows)].add(replacement-emb[0,mx.array(rows)])
    mask=mx.array(ids==lc['image_patch_token'])[None,:,None]
    n_layers=lc['num_hidden_layers']
    hidden=llm(emb,pos,mask,keep_layers=set(mc['selected_hidden_states_layers'])|{n_layers})
    mx.eval(hidden);del llm,emb,replacement,image_embeds,queries;release()
    report['llm_s']=time.monotonic()-t;report['llm_peak_gib']=mx.get_peak_memory()/2**30
    print('llm',len(ids),'tokens',report['llm_s'],'peak',report['llm_peak_gib'],flush=True)
    return hidden,gen_rows,n_text

def encode_condition(hidden,gen_rows,n_text,weights=WEIGHTS,report=None):
    report={} if report is None else report
    lc=config('mllm/config.json')['llm_config'];mc=config('mlp/config.json');n_layers=lc['num_hidden_layers']
    mx.reset_peak_memory();t=time.monotonic()
    conditioner=load_conditioner(lc,mc,weights)
    cond,cond2=conditioner(hidden,n_layers,mx.array(gen_rows),n_text)
    mx.eval(cond,cond2)
    del hidden,conditioner;release()
    report['connector_s']=time.monotonic()-t;report['connector_peak_gib']=mx.get_peak_memory()/2**30
    print('condition',cond.shape,cond2.shape,report['connector_s'],flush=True)
    if not (bool(mx.all(mx.isfinite(cond)).item()) and bool(mx.all(mx.isfinite(cond2)).item())):raise RuntimeError("invalid conditions")
    return cond,cond2

def encode_image(image,prompt,weights=WEIGHTS,report=None):
    return encode_condition(*encode_hidden(image,prompt,weights,report),weights=weights,report=report)

def studio_to_official(w):
    """Reverse the published ComfyUI conversion (fused QKV; renamed I/O and norms)."""
    out={}
    for k,v in w.items():
        if '.attention.qkv.weight' in k:
            base=k.replace('qkv.weight','')
            q,kk,vv=mx.split(v,3,axis=0)
            out.update({base+'to_q.weight':q,base+'to_k.weight':kk,base+'to_v.weight':vv})
            continue
        k=k.replace('.attention.out.','.attention.to_out.0.').replace('.attention.q_norm.','.attention.norm_q.').replace('.attention.k_norm.','.attention.norm_k.')
        if k.startswith('x_embedder.'):k='all_x_embedder.2-1.'+k[len('x_embedder.'):]
        if k.startswith('final_layer.'):k='all_final_layer.2-1.'+k[len('final_layer.'):]
        if k in out:raise ValueError('duplicate DiT key')
        out[k]=v
    return out

def load_dit(weights=WEIGHTS, *, bits=None, fused=False, eval_interval=1, trim_output=False, quant_execution="packed"):
    if quant_execution=="dequant" and bits is None:raise ValueError("dequant requires --dit-bits")
    model=DiT(config('transformer/config.json'),config('mlp/config.json'))
    w=studio_to_official(mx.load(str(weights/'dit/ming_image_0.2_design_layer_bf16.safetensors')))
    index=config('transformer/diffusion_pytorch_model.safetensors.index.json')['weight_map']
    if set(w)!=set(index):raise ValueError(f"DiT keys missing={sorted(set(index)-set(w))[:20]}, extra={sorted(set(w)-set(index))[:20]}")
    model.load_weights(list(w.items()),strict=True)
    del w
    if eval_interval<1:raise ValueError("eval_interval must be positive")
    model.eval_interval=eval_interval;model.trim_output=trim_output
    if bits or fused:
        from .optimization import optimize_dit
        optimize_dit(model,bits=bits,fused=fused,quant_execution=quant_execution)
    mx.eval(model.parameters())
    return model

def reference_latent(image,size,weights=WEIGHTS):
    vae=load_vae(weights/'vae.safetensors',config('vae/config.json'))
    h,w=size
    img=image.convert('RGBA').resize((w,h),Image.Resampling.BILINEAR)
    x=mx.array(np.asarray(img,dtype=np.float32)/127.5-1)[None].astype(mx.bfloat16)
    z=vae.encode(x);mx.eval(z);del vae;release()
    return z

def run(image_path,prompt,out,*,num_layers,steps=12,cfg=2.,seed=42,resolution=512,encode_only=False,from_conditions=None,dit_bits=None,fused_projections=False,cfg_batch=False,eval_interval=1,trim_output=False,quant_execution="packed"):
    if num_layers<1 or steps<1 or not 0<=cfg or seed<0:raise ValueError('invalid inference arguments')
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'create-only output: {out}')
    out.mkdir(exist_ok=True,parents=True)
    image=Image.open(image_path)
    report=dict(model='inclusionAI/Ming-Image-0.2-Design-Layer',source_revision='8cee63bf56703672f8a3a3b0a92fb34b9424d1ec',llm='Q8 shared MLLM',dit='BF16 converted Layer',input_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),prompt=prompt,num_layers=num_layers,steps=steps,cfg=cfg,seed=seed,resolution=resolution,stage='started')
    def record(): (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    report['optimization']=dict(dit_bits=dit_bits,fused_projections=fused_projections,cfg_batch=cfg_batch,eval_interval=eval_interval,trim_output=trim_output,quant_execution=quant_execution,shared_image_refiner=True)
    if dit_bits:report['dit']=f'Q{dit_bits} affine, BF16 non-projection weights'
    record();start=time.monotonic()
    mx.set_cache_limit(256<<20)
    size=bucket(image.height,image.width,resolution);report['bucket']=list(size)
    if from_conditions:
        saved,metadata=mx.load(str(from_conditions),return_metadata=True)
        if metadata.get('input_sha256')!=report['input_sha256'] or metadata.get('prompt')!=prompt:raise ValueError('condition provenance mismatch')
        cond,cond2=saved['cond'],saved['cond2']
    else:cond,cond2=encode_image(image,prompt,report=report)
    mx.eval(cond,cond2)
    mx.save_safetensors(str(out/'conditions.safetensors'),{'cond':cond,'cond2':cond2},metadata={'input_sha256':report['input_sha256'],'prompt':prompt})
    report['stage']='encoded';record()
    if encode_only:return report
    ref=reference_latent(image,size)
    mx.reset_peak_memory();t=time.monotonic()
    dit=load_dit(bits=dit_bits,fused=fused_projections,eval_interval=eval_interval,trim_output=trim_output,quant_execution=quant_execution);report['dit_load_s']=time.monotonic()-t
    report['dit_load_peak_gib']=mx.get_peak_memory()/2**30
    report['dit_resident_gib']=mx.get_active_memory()/2**30
    mx.reset_peak_memory()
    timings=[];last=time.monotonic()
    def callback(i,lat):
        nonlocal last
        timings.append(time.monotonic()-last);last=time.monotonic()
        report['step_s']=timings;report['dit_peak_gib']=mx.get_peak_memory()/2**30
        print('denoise',i,'/',steps,'seconds',timings[-1],'peak GiB',report['dit_peak_gib'],flush=True)
        record()
    z=sample(dit,config('scheduler/scheduler_config.json'),ref,cond,cond2,num_layers=num_layers,steps=steps,seed=seed,cfg=cfg,callback=callback,cfg_batch=cfg_batch)
    mx.eval(z);report['stage']='denoised';record()
    mx.save_safetensors(str(out/'latents.safetensors'),{'latents':z})
    del dit,ref,cond,cond2;release()
    mx.reset_peak_memory();t=time.monotonic()
    vae=load_vae(WEIGHTS/'vae.safetensors',config('vae/config.json'))
    layers=[]
    for i in range(num_layers):
        y=vae.decode_latent(z[:,:,i].astype(mx.bfloat16));mx.eval(y)
        if not bool(mx.all(mx.isfinite(y)).item()):raise RuntimeError('non-finite decoded layer')
        a=np.array(mx.clip(y[0].astype(mx.float32)*.5+.5,0,1))
        a=np.rint(a*255).astype(np.uint8);im=Image.fromarray(a,'RGBA')
        im.save(out/f'layer-{i+1:02d}.png');layers.append(im)
    comp=Image.new('RGBA',layers[0].size)
    for im in reversed(layers):comp.alpha_composite(im)
    comp.save(out/'composite.png')
    report['layers']=[dict(size=list(im.size),alpha_coverage=float((np.asarray(im)[...,3]>127).mean())) for im in layers]
    report['decode_s']=time.monotonic()-t;report['decode_peak_gib']=mx.get_peak_memory()/2**30
    report['total_s']=time.monotonic()-start;report['stage']='generated_pending_visual_qa';record()
    print(json.dumps(report,indent=2),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--prompt-file',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--layers',type=int,required=True);p.add_argument('--steps',type=int,default=12);p.add_argument('--cfg',type=float,default=2.);p.add_argument('--seed',type=int,default=42);p.add_argument('--resolution',type=int,choices=[512,1024],default=512);p.add_argument('--encode-only',action='store_true');p.add_argument('--from-conditions',type=Path);p.add_argument('--dit-bits',type=int,choices=[4,6,8]);p.add_argument('--fused-projections',action='store_true');p.add_argument('--cfg-batch',action='store_true');p.add_argument('--eval-interval',type=int,default=1);p.add_argument('--trim-output',action='store_true');p.add_argument('--quant-execution',choices=['packed','dequant'],default='packed');a=p.parse_args()
    run(a.image,a.prompt_file.read_text().strip(),a.out,num_layers=a.layers,steps=a.steps,cfg=a.cfg,seed=a.seed,resolution=a.resolution,encode_only=a.encode_only,from_conditions=a.from_conditions,dit_bits=a.dit_bits,fused_projections=a.fused_projections,cfg_batch=a.cfg_batch,eval_interval=a.eval_interval,trim_output=a.trim_output,quant_execution=a.quant_execution)

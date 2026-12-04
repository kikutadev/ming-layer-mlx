"""Staged Ming-Image-0.2-Design-Layer MLX inference. No torch at runtime."""
import argparse, gc, hashlib, json, re, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from PIL import Image
from .vision import VisionEncoder,preprocess
from .llm import BailingLLM,StreamingBailingLLM,t_scale_rope_index
from .connector import Conditioner,Qwen2Layer
from .quantize import quantize_module
from .dit import DiT,TransformerBlock
from .sampling import sample
from .vae_weights import load_vae

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs'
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

def load_conditioner(llm_cfg,mlp_cfg,weights=WEIGHTS,stream_connector=True):
    ccfg=config('connector/config.json')
    model=Conditioner(llm_cfg['hidden_size'],dict(ccfg,num_hidden_layers=0) if stream_connector else ccfg,mlp_cfg)
    w=load_mlp(weights)
    files=sorted((weights/'official').glob('model-*-of-*.safetensors'))
    if len(files)!=2:raise FileNotFoundError('two verified official Layer connector shards required')
    pending={}
    for f in files:
        data=mx.load(str(f))
        for k,v in data.items():
            if k in ('lm_head.weight','model.embed_tokens.weight'):continue
            if not k.startswith('model.'):raise KeyError(k)
            name=k[6:]
            if stream_connector and name.startswith('layers.'):
                if name in pending:raise ValueError("duplicate connector weight")
                pending[name]=v
            else:w['connector.'+name]=v.astype(mx.bfloat16)
        mx.eval(w);del data;release()
    model.load_weights(list(w.items()),strict=True)
    mx.eval(model.parameters())
    if stream_connector:
        def stream_layers():
            for i in range(ccfg['num_hidden_layers']):
                prefix=f'layers.{i}.'
                layer=Qwen2Layer(ccfg)
                layer.load_weights([(k[len(prefix):],pending.pop(k).astype(mx.bfloat16)) for k in list(pending) if k.startswith(prefix)],strict=True)
                yield layer
                del layer;release()
            if pending:raise ValueError(f'unused connector weights: {list(pending)[:5]}')
        model.connector._stream_layers=stream_layers
    return model

def encode_hidden(image,prompt,weights=WEIGHTS,report=None,stream_llm=True):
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
    report['llm_streaming']=stream_llm
    if stream_llm:
        files=sorted((weights/'llm').glob('llm-q8-*.safetensors'))
        if len(files)!=4:raise FileNotFoundError('four verified LLM Q8 shards required')
        llm=StreamingBailingLLM(lc,files)
    else:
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

def encode_condition(hidden,gen_rows,n_text,weights=WEIGHTS,report=None,stream_connector=True):
    report={} if report is None else report
    lc=config('mllm/config.json')['llm_config'];mc=config('mlp/config.json');n_layers=lc['num_hidden_layers']
    mx.reset_peak_memory();t=time.monotonic()
    report["connector_streaming"]=stream_connector
    conditioner=load_conditioner(lc,mc,weights,stream_connector=stream_connector)
    cond,cond2=conditioner(hidden,n_layers,mx.array(gen_rows),n_text)
    mx.eval(cond,cond2)
    del hidden,conditioner;release()
    report['connector_s']=time.monotonic()-t;report['connector_peak_gib']=mx.get_peak_memory()/2**30
    print('condition',cond.shape,cond2.shape,report['connector_s'],flush=True)
    if not (bool(mx.all(mx.isfinite(cond)).item()) and bool(mx.all(mx.isfinite(cond2)).item())):raise RuntimeError("invalid conditions")
    return cond,cond2

def encode_image(image,prompt,weights=WEIGHTS,report=None,stream_llm=True,stream_connector=True):
    return encode_condition(*encode_hidden(image,prompt,weights,report,stream_llm=stream_llm),weights=weights,report=report,stream_connector=stream_connector)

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

def load_dit(weights=WEIGHTS, *, bits=None, fused=False, eval_interval=1, trim_output=False, quant_execution="packed", trim_last_block=False, fp16_attention=False, fp16_projections=False, ffn_chunk=0, packed_qkv=False, fused_mod_norm=False, stream_dit=False, stream_refiners=False,head_chunk=0):
    if head_chunk<0:raise ValueError("head_chunk must be nonnegative")
    if head_chunk and (bits or fp16_projections):raise ValueError("head chunk supports dense projections only")
    if stream_refiners and not stream_dit:raise ValueError("stream_refiners requires stream_dit")
    if stream_dit and (bits or fp16_projections or fp16_attention):
        raise ValueError("streamed DiT currently supports BF16 weights and attention only")
    if packed_qkv and not fused:raise ValueError("packed QKV requires fused projections")
    if ffn_chunk<0:raise ValueError("ffn_chunk must be nonnegative")
    if fp16_projections and bits:raise ValueError("scaled FP16 projections and quantized projections are mutually exclusive")
    if quant_execution=="dequant" and bits is None:raise ValueError("dequant requires --dit-bits")
    dcfg=config('transformer/config.json')
    init_cfg=dict(dcfg)
    if stream_dit:init_cfg['n_layers']=0
    if stream_refiners:init_cfg['n_refiner_layers']=0
    model=DiT(init_cfg,config('mlp/config.json'))
    weight_path=weights/'dit/ming_image_0.2_design_layer_bf16.safetensors'
    w=studio_to_official(mx.load(str(weight_path)))
    index=config('transformer/diffusion_pytorch_model.safetensors.index.json')['weight_map']
    if set(w)!=set(index):raise ValueError(f"DiT keys missing={sorted(set(index)-set(w))[:20]}, extra={sorted(set(w)-set(index))[:20]}")
    streamed_prefixes=tuple(p for p,enabled in (("layers.",stream_dit),("noise_refiner.",stream_refiners),("context_refiner.",stream_refiners)) if enabled)
    model.load_weights([(k,v) for k,v in w.items() if not k.startswith(streamed_prefixes)],strict=True)
    del w
    if eval_interval<1:raise ValueError("eval_interval must be positive")
    model.eval_interval=eval_interval;model.trim_output=trim_output
    if bits or fused:
        from .optimization import optimize_dit
        optimize_dit(model,bits=bits,fused=fused,quant_execution=quant_execution)
    mx.eval(model.parameters())
    if fp16_projections:
        from .optimization import enable_fp16_projections
        enable_fp16_projections(model)
    if ffn_chunk:
        for blocks in (model.noise_refiner,model.context_refiner,model.layers):
            for block in blocks:block.feed_forward.chunk_size=ffn_chunk
    if head_chunk:
        for blocks in (model.noise_refiner,model.context_refiner,model.layers):
            for block in blocks:block.attention.head_chunk=head_chunk
    if packed_qkv:
        for blocks in (model.noise_refiner,model.context_refiner,model.layers):
            for block in blocks:block.attention.packed_qkv=True
    if fused_mod_norm:
        for blocks in (model.noise_refiner,model.layers):
            for block in blocks:block.fused_mod_norm=True
    if stream_dit:
        def stream_blocks(group,count,modulation):
            # Reopen the lazy safetensors mapping for each branch. Never
            # materialize all 30 joint blocks or retain consumed arrays.
            from .optimization import fuse_block
            raw=mx.load(str(weight_path))
            pending={k:v for k,v in raw.items() if k.startswith(group+".")}
            del raw
            for i in range(count):
                prefix=f'{group}.{i}.'
                # Convert original names while the full layer prefix is
                # present, then strip it for the standalone block.
                w=studio_to_official({k:pending.pop(k) for k in list(pending) if k.startswith(prefix)})
                block=TransformerBlock(dcfg['dim'],dcfg['n_heads'],dcfg['norm_eps'],dcfg['qk_norm'],modulation=modulation)
                block.load_weights([(k[len(prefix):],v) for k,v in w.items()],strict=True)
                del w
                if fused:fuse_block(block)
                block.attention.packed_qkv=packed_qkv
                block.attention.head_chunk=head_chunk
                block.fused_mod_norm=fused_mod_norm and modulation
                block.feed_forward.chunk_size=ffn_chunk
                yield block
                del block;release()
            if pending:raise ValueError("unused streamed DiT weights")
        model._stream_joint=lambda:stream_blocks("layers",dcfg['n_layers'],True)
        if stream_refiners:
            n_ref=dcfg.get('n_refiner_layers',2)
            model._stream_noise=lambda:stream_blocks("noise_refiner",n_ref,True)
            model._stream_context=lambda:stream_blocks("context_refiner",n_ref,False)
        model._stream_joint_count=dcfg['n_layers']
    model.trim_last_block=trim_last_block
    if fp16_attention:
        from .optimization import enable_fp16_attention
        model.fp16_attention_count=enable_fp16_attention(model)
    return model

def reference_latent(image,size,weights=WEIGHTS,*,tile_rows=0):
    vae=load_vae(weights/'vae.safetensors',config('vae/config.json'),tile_rows=tile_rows)
    h,w=size
    img=image.convert('RGBA').resize((w,h),Image.Resampling.BILINEAR)
    x=mx.array(np.asarray(img,dtype=np.float32)/127.5-1)[None].astype(mx.bfloat16)
    z=vae.encode(x);mx.eval(z);del vae;release()
    return z

def run(image_path,prompt,out,*,num_layers,steps=12,cfg=2.,seed=42,resolution=512,encode_only=False,from_conditions=None,dit_bits=None,fused_projections=False,cfg_batch=False,eval_interval=1,trim_output=False,quant_execution="packed",trim_last_block=False,fp16_attention=False,cfg_reuse=1,skip_zero=True,block_cache_threshold=0.,block_cache_max_hits=1,fp16_projections=False,refine_from=None,refine_start_step=10,ffn_chunk=0,packed_qkv=False,checkpoint_every=0,resume_from=None,fused_mod_norm=False,stream_llm=True,stream_connector=True,stream_dit=False,vae_tile_rows=0,stream_refiners=False,vae_eval_resnets=False,block_cache_frame_guard=False,head_chunk=0,solver="euler",scheduler_shift=None,grouped_cache_threshold=0.,grouped_cache_size=6,cfg_extrapolate_threshold=0.,token_reuse_fraction=0.,token_reuse_threshold=.25,token_cache_gib=8.,token_max_age=1):
    if token_reuse_fraction and (checkpoint_every or resume_from or refine_from):
        raise ValueError("token reuse requires fresh sampling")
    if grouped_cache_threshold and (checkpoint_every or resume_from or refine_from):
        raise ValueError("grouped cache does not support checkpoint/resume or refinement")
    if scheduler_shift is not None and (not np.isfinite(scheduler_shift) or scheduler_shift<=0):raise ValueError("scheduler_shift must be finite and positive")
    if solver not in ("euler","ab2"):raise ValueError("unknown solver")
    if solver=="ab2" and (checkpoint_every or resume_from or refine_from or cfg_reuse!=1 or block_cache_threshold>0 or not skip_zero):
        raise ValueError("AB2 requires fresh full-CFG sampling, no cache, no checkpoint/resume or warm start")
    if checkpoint_every<0:raise ValueError('checkpoint_every must be nonnegative')
    if (checkpoint_every or resume_from) and (cfg_reuse!=1 or block_cache_threshold>0 or refine_from is not None):
        raise ValueError('checkpoint/resume supports stateless sampling without refinement only')
    if resume_from is not None and from_conditions is None:
        from_conditions=Path(resume_from).parent/'conditions.safetensors'
    if num_layers<1 or steps<1 or not 0<=cfg or seed<0:raise ValueError('invalid inference arguments')
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'create-only output: {out}')
    out.mkdir(exist_ok=True,parents=True)
    image=Image.open(image_path)
    report=dict(model='inclusionAI/Ming-Image-0.2-Design-Layer',source_revision='8cee63bf56703672f8a3a3b0a92fb34b9424d1ec',llm='Q8 shared MLLM',dit='BF16 converted Layer',input_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),prompt=prompt,num_layers=num_layers,steps=steps,cfg=cfg,seed=seed,resolution=resolution,stage='started')
    def record(): (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    report['optimization']=dict(dit_bits=dit_bits,fused_projections=fused_projections,cfg_batch=cfg_batch,eval_interval=eval_interval,trim_output=trim_output,quant_execution=quant_execution,shared_image_refiner=True,trim_last_block=trim_last_block,fp16_attention=fp16_attention,fp16_projections=fp16_projections,ffn_chunk=ffn_chunk,cfg_reuse=cfg_reuse,skip_zero=skip_zero,block_cache_threshold=block_cache_threshold,block_cache_max_hits=block_cache_max_hits,packed_qkv=packed_qkv,fused_mod_norm=fused_mod_norm,stream_dit=stream_dit,vae_tile_rows=vae_tile_rows,stream_refiners=stream_refiners,vae_eval_resnets=vae_eval_resnets,block_cache_frame_guard=block_cache_frame_guard,head_chunk=head_chunk,solver=solver)
    if scheduler_shift is not None:report['optimization']['scheduler_shift']=scheduler_shift
    if grouped_cache_threshold:report['optimization'].update(grouped_cache_threshold=grouped_cache_threshold,grouped_cache_size=grouped_cache_size)
    if cfg_extrapolate_threshold:report['optimization']['cfg_extrapolate_threshold']=cfg_extrapolate_threshold
    if token_reuse_fraction:report['optimization'].update(token_reuse_fraction=token_reuse_fraction,token_reuse_threshold=token_reuse_threshold,token_cache_gib=token_cache_gib,token_max_age=token_max_age)
    if dit_bits:report['dit']=f'Q{dit_bits} affine, BF16 non-projection weights'
    record();start=time.monotonic()
    mx.set_cache_limit(256<<20)
    size=bucket(image.height,image.width,resolution);report['bucket']=list(size)
    if from_conditions:
        saved,metadata=mx.load(str(from_conditions),return_metadata=True)
        if metadata.get('input_sha256')!=report['input_sha256'] or metadata.get('prompt')!=prompt:raise ValueError('condition provenance mismatch')
        cond,cond2=saved['cond'],saved['cond2']
    else:cond,cond2=encode_image(image,prompt,report=report,stream_llm=stream_llm,stream_connector=stream_connector)
    mx.eval(cond,cond2)
    mx.save_safetensors(str(out/'conditions.safetensors'),{'cond':cond,'cond2':cond2},metadata={'input_sha256':report['input_sha256'],'prompt':prompt})
    report['stage']='encoded';record()
    scheduler=config('scheduler/scheduler_config.json')
    if scheduler_shift is not None:scheduler['shift']=scheduler_shift
    resume_latents=None;resume_step=0;signature=None
    if checkpoint_every or resume_from:
        from .checkpoint import fingerprint,load_checkpoint,save_checkpoint
        signature=fingerprint(report,scheduler,out/'conditions.safetensors')
        if resume_from:
            resume_latents,resume_step=load_checkpoint(resume_from,signature,steps)
            report['resumed_after_step']=resume_step
            record()
    if encode_only:return report
    ref=reference_latent(image,size,tile_rows=vae_tile_rows)
    initial_clean=None
    if refine_from is not None:
        from .refinement import prepare_refinement
        initial_clean,provenance=prepare_refinement(refine_from,ref,report)
        report['refinement']=provenance
        report['refinement']['start_step']=refine_start_step
        record()
    mx.reset_peak_memory();t=time.monotonic()
    dit=load_dit(bits=dit_bits,fused=fused_projections,eval_interval=eval_interval,trim_output=trim_output,quant_execution=quant_execution,trim_last_block=trim_last_block,fp16_attention=fp16_attention,fp16_projections=fp16_projections,ffn_chunk=ffn_chunk,packed_qkv=packed_qkv,fused_mod_norm=fused_mod_norm,stream_dit=stream_dit,stream_refiners=stream_refiners,head_chunk=head_chunk);report['dit_load_s']=time.monotonic()-t
    report['dit_load_peak_gib']=mx.get_peak_memory()/2**30
    report['fp16_attention_count']=getattr(dit,'fp16_attention_count',0)
    report['dit_resident_gib']=mx.get_active_memory()/2**30
    mx.reset_peak_memory()
    timings=[];last=time.monotonic()
    def callback(i,lat):
        nonlocal last
        timings.append(time.monotonic()-last);last=time.monotonic()
        report['step_s']=timings;report['dit_peak_gib']=mx.get_peak_memory()/2**30
        print('denoise',i,'/',steps,'seconds',timings[-1],'peak GiB',report['dit_peak_gib'],flush=True)
        if checkpoint_every and (i%checkpoint_every==0 or i==steps):
            save_checkpoint(out/'checkpoint.safetensors',lat,i,signature)
            report['checkpoint_step']=i
        record()
    sample_stats={}
    report['sampling_stats']=sample_stats
    all_z=sample(dit,scheduler,ref,cond,cond2,num_layers=num_layers,steps=steps,seed=seed,cfg=cfg,callback=callback,cfg_batch=cfg_batch,cfg_reuse=cfg_reuse,skip_zero=skip_zero,stats=sample_stats,block_cache_threshold=block_cache_threshold,block_cache_max_hits=block_cache_max_hits,initial_clean=initial_clean,start_step=refine_start_step-1 if refine_from is not None else resume_step,return_full=True,resume_latents=resume_latents,block_cache_frame_guard=block_cache_frame_guard,solver=solver,grouped_cache_threshold=grouped_cache_threshold,grouped_cache_size=grouped_cache_size,cfg_extrapolate_threshold=cfg_extrapolate_threshold,token_reuse_fraction=token_reuse_fraction,token_reuse_threshold=token_reuse_threshold,token_cache_gib=token_cache_gib,token_max_age=token_max_age)
    z=all_z[:,:,1:];mx.eval(z);report['stage']='denoised';record()
    mx.save_safetensors(str(out/'latents.safetensors'),{'latents':z,'frame0':all_z[:,:,:1]})
    del dit,ref,cond,cond2,initial_clean,all_z,resume_latents;release()
    mx.reset_peak_memory();t=time.monotonic()
    vae=load_vae(WEIGHTS/'vae.safetensors',config('vae/config.json'),tile_rows=vae_tile_rows,eval_resnets=vae_eval_resnets)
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
    p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--prompt-file',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--layers',type=int,required=True);p.add_argument('--steps',type=int,default=12);p.add_argument('--cfg',type=float,default=2.);p.add_argument('--seed',type=int,default=42);p.add_argument('--resolution',type=int,choices=[512,1024],default=512);p.add_argument('--encode-only',action='store_true');p.add_argument('--from-conditions',type=Path);p.add_argument('--dit-bits',type=int,choices=[4,6,8]);p.add_argument('--fused-projections',action='store_true');p.add_argument('--cfg-batch',action='store_true');p.add_argument('--eval-interval',type=int,default=1);p.add_argument('--trim-output',action='store_true');p.add_argument('--quant-execution',choices=['packed','dequant'],default='packed');p.add_argument('--trim-last-block',action='store_true');p.add_argument('--fp16-attention',action='store_true');p.add_argument('--cfg-reuse',type=int,default=1);p.add_argument('--keep-zero-step',action='store_true');p.add_argument('--block-cache-threshold',type=float,default=0.);p.add_argument('--block-cache-max-hits',type=int,default=1);p.add_argument('--fp16-projections',action='store_true');p.add_argument('--refine-from',type=Path);p.add_argument('--refine-start-step',type=int,default=10);p.add_argument('--ffn-chunk',type=int,default=0);p.add_argument('--packed-qkv',action='store_true');p.add_argument('--checkpoint-every',type=int,default=0);p.add_argument('--resume-from',type=Path);p.add_argument('--fused-mod-norm',action='store_true');p.add_argument('--stream-llm',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--stream-connector',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--stream-dit',action='store_true');p.add_argument('--vae-tile-rows',type=int,default=0);p.add_argument('--stream-refiners',action='store_true');p.add_argument('--vae-eval-resnets',action='store_true');p.add_argument('--block-cache-frame-guard',action='store_true');p.add_argument('--head-chunk',type=int,default=0);p.add_argument('--solver',choices=['euler','ab2'],default='euler');p.add_argument('--scheduler-shift',type=float,help='Experimental static sigma shift; default is official 6');p.add_argument('--grouped-cache-threshold',type=float,default=0.);p.add_argument('--grouped-cache-size',type=int,default=6);p.add_argument('--cfg-extrapolate-threshold',type=float,default=0.);p.add_argument('--token-reuse-fraction',type=float,default=0.);p.add_argument('--token-reuse-threshold',type=float,default=.25);p.add_argument('--token-cache-gib',type=float,default=8.);p.add_argument('--token-max-age',type=int,default=1);a=p.parse_args()
    run(a.image,a.prompt_file.read_text().strip(),a.out,num_layers=a.layers,steps=a.steps,cfg=a.cfg,seed=a.seed,resolution=a.resolution,encode_only=a.encode_only,from_conditions=a.from_conditions,dit_bits=a.dit_bits,fused_projections=a.fused_projections,cfg_batch=a.cfg_batch,eval_interval=a.eval_interval,trim_output=a.trim_output,quant_execution=a.quant_execution,trim_last_block=a.trim_last_block,fp16_attention=a.fp16_attention,cfg_reuse=a.cfg_reuse,skip_zero=not a.keep_zero_step,block_cache_threshold=a.block_cache_threshold,block_cache_max_hits=a.block_cache_max_hits,fp16_projections=a.fp16_projections,refine_from=a.refine_from,refine_start_step=a.refine_start_step,ffn_chunk=a.ffn_chunk,packed_qkv=a.packed_qkv,checkpoint_every=a.checkpoint_every,resume_from=a.resume_from,fused_mod_norm=a.fused_mod_norm,stream_llm=a.stream_llm,stream_connector=a.stream_connector,stream_dit=a.stream_dit,vae_tile_rows=a.vae_tile_rows,stream_refiners=a.stream_refiners,vae_eval_resnets=a.vae_eval_resnets,block_cache_frame_guard=a.block_cache_frame_guard,head_chunk=a.head_chunk,solver=a.solver,scheduler_shift=a.scheduler_shift,grouped_cache_threshold=a.grouped_cache_threshold,grouped_cache_size=a.grouped_cache_size,cfg_extrapolate_threshold=a.cfg_extrapolate_threshold,token_reuse_fraction=a.token_reuse_fraction,token_reuse_threshold=a.token_reuse_threshold,token_cache_gib=a.token_cache_gib,token_max_age=a.token_max_age)

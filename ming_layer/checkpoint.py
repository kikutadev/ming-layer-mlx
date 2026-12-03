"""Atomic Euler checkpoints. Resume only stateless sampling modes."""
import hashlib,json,os
from pathlib import Path
import mlx.core as mx

def fingerprint(report,scheduler,condition_path):
    keys=('model','source_revision','input_sha256','prompt','num_layers','steps','cfg','seed','resolution','bucket','optimization')
    data={k:report[k] for k in keys}
    data['scheduler']=scheduler
    runtime=Path(__file__).parent
    data['runtime_sha256']={name:hashlib.sha256((runtime/name).read_bytes()).hexdigest() for name in
        ('sampling.py','scheduler.py','dit.py','kernels.py','optimization.py','torch_rng.py','pipeline.py','vae.py','vae_weights.py')}
    data['mlx_version']=mx.__version__
    data['environment']={k:os.environ.get(k,'1') for k in ('MING_FUSED_ROPE','MING_DROP_PAD')}
    # Include tensor values, not the potentially nondeterministic header order.
    import numpy as np
    cond=mx.load(str(condition_path))
    digest=hashlib.sha256()
    for name in sorted(cond):
        a=cond[name];digest.update(name.encode());digest.update(str(a.dtype).encode());digest.update(str(a.shape).encode())
        digest.update(np.array(a.astype(mx.float32)).tobytes())
    data['conditions_sha256']=digest.hexdigest()
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def save_checkpoint(path,latents,completed_step,signature):
    path=Path(path)
    temp=path.with_name(path.stem+'.new.safetensors')
    mx.save_safetensors(str(temp),{'latents':latents},metadata={'completed_step':str(completed_step),'signature':signature})
    os.replace(temp,path)

def load_checkpoint(path,signature,steps):
    data,metadata=mx.load(str(path),return_metadata=True)
    if metadata.get('signature')!=signature:raise ValueError('checkpoint provenance mismatch')
    step=int(metadata['completed_step'])
    if not 1<=step<=steps:raise ValueError('invalid completed step')
    return data['latents'],step

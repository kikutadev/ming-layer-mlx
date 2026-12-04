"""Real teacher-latent training feasibility, not a trained release or quality result."""
import argparse,hashlib,json,statistics,time,gc,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from PIL import Image
from ming_layer.student import DirectLayerStudent,latent_loss
from ming_layer.pipeline import reference_latent,release

def load(entry,root):
    source=root/entry['source'];run=root/entry['run']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==entry['source_sha256']
    conditions,meta=mx.load(str(run/'conditions.safetensors'),return_metadata=True)
    assert meta['input_sha256']==entry['source_sha256'] and meta['prompt']==entry['prompt']
    target=mx.load(str(run/'latents.safetensors'))['latents'].astype(mx.float32)
    t=time.perf_counter()
    ref=reference_latent(Image.open(source),tuple(entry['bucket'])).astype(mx.float32)
    mx.eval(ref,target,conditions['cond2'])
    elapsed=time.perf_counter()-t
    assert target.shape==(ref.shape[0],ref.shape[1],entry['layers'],*ref.shape[2:])
    return ref,conditions['cond2'].astype(mx.float32),target,entry['layers'],elapsed

def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--updates',type=int,default=12)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    data=json.loads(a.index.read_text())['entries'];by={x['case']:x for x in data}
    train=by['star-witch'];hold=by['forest-elf']
    assert train['fold']=='train' and hold['fold']=='heldout' and train['source_sha256']!=hold['source_sha256']
    mx.random.seed(42);mx.set_cache_limit(512<<20)
    model=DirectLayerStudent();optimizer=optim.AdamW(learning_rate=3e-4)
    params=sum(x.size for _,x in tree_flatten(model.parameters()))
    def prepare(entry):
        return load(entry,root)
    x,c,y,n,encode=prepare(train)
    def loss_fn(m,x,c,y,n):return latent_loss(m(x,c,n),y)
    loss_grad=nn.value_and_grad(model,loss_fn)
    before=float(loss_fn(model,x,c,y,n).item())
    losses=[];times=[]
    for i in range(a.updates):
        t=time.perf_counter();loss,grads=loss_grad(model,x,c,y,n)
        optimizer.update(model,grads);mx.eval(model.parameters(),optimizer.state,loss)
        value=float(loss.item());assert value==value and abs(value)<1e6
        losses.append(value);times.append(time.perf_counter()-t)
        print('train',i+1,value,times[-1],flush=True)
    after=float(loss_fn(model,x,c,y,n).item())
    a.out.mkdir(parents=True,exist_ok=True)
    model.save_weights(str(a.out/'smoke-student.safetensors'))
    del x,c,y,optimizer,grads;release()
    x,c,y,n,held_encode=prepare(hold)
    # A random-init/student comparison demonstrates plumbing only. No
    # generalization claim from one training and one held-out illustration.
    pred=model(x,c,n);mx.eval(pred)
    held_loss=float(latent_loss(pred,y).item())
    del pred
    timings=[];mx.reset_peak_memory()
    for _ in range(3):
        t=time.perf_counter();pred=model(x,c,n);mx.eval(pred);timings.append(time.perf_counter()-t)
    assert bool(mx.all(mx.isfinite(pred)).item())
    report=dict(scope='Single-example teacher-latent training smoke; one held-out source. Not trained quality, not end-to-end latency. Excludes MLLM and VAE decoding.',parameters=params,train_case=train['case'],heldout_case=hold['case'],updates=a.updates,train_loss_before=before,train_loss_after=after,train_losses=losses,train_step_s=times,train_reference_encode_s=encode,heldout_latent_loss=held_loss,heldout_reference_encode_s=held_encode,heldout_output_shape=list(pred.shape),forward_s=timings,forward_median_s=statistics.median(timings),forward_peak_gib=mx.get_peak_memory()/2**30)
    (a.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report,flush=True)
if __name__=='__main__':main()

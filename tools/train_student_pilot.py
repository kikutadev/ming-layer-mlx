"""Small-corpus pilot; not a release. Fixed source-hash split, no held-out tuning."""
import argparse,json,random,time,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from ming_layer.student import DirectLayerStudent,latent_loss
from tools.train_student_smoke import load

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=20);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];data=json.loads(a.index.read_text())['entries']
    train=[x for x in data if x['fold']=='train'];hold=[x for x in data if x['fold']=='heldout']
    assert train and hold and not ({x['source_sha256'] for x in train}&{x['source_sha256'] for x in hold})
    mx.random.seed(42);rng=random.Random(42);mx.set_cache_limit(512<<20)
    model=DirectLayerStudent();opt=optim.AdamW(learning_rate=3e-4)
    samples={x['case']:load(x,root) for x in data}
    def loss(m,x,c,y,n):return latent_loss(m(x,c,n),y)
    grad=nn.value_and_grad(model,loss)
    def evaluate(entries):
        return {e['case']:float(loss(model,*samples[e['case']][:4]).item()) for e in entries}
    before=dict(train=evaluate(train),heldout=evaluate(hold))
    history=[];t=time.perf_counter()
    for epoch in range(a.epochs):
        order=train[:];rng.shuffle(order);values=[]
        for e in order:
            v,g=grad(model,*samples[e['case']][:4])
            opt.update(model,g);mx.eval(model.parameters(),opt.state,v)
            values.append(float(v.item()))
        history.append(statistics.mean(values))
        print('epoch',epoch+1,history[-1],flush=True)
    after=dict(train=evaluate(train),heldout=evaluate(hold))
    a.out.mkdir(parents=True,exist_ok=False)
    model.save_weights(str(a.out/'student-pilot.safetensors'))
    report=dict(scope='Small existing teacher corpus pilot; source-hash holdout only. Latent objective only, no claim of semantic separation.',train=[x['case'] for x in train],heldout=[x['case'] for x in hold],epochs=a.epochs,updates=a.epochs*len(train),parameters=sum(x.size for _,x in tree_flatten(model.parameters())),before=before,after=after,train_history=history,train_eval_s=time.perf_counter()-t)
    (a.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report,flush=True)
if __name__=='__main__':main()

"""Index native teacher outputs from the existing gallery, without duplicating images."""
import argparse,hashlib,json
from pathlib import Path

MATCH=('model','source_revision','input_sha256','prompt','num_layers','steps','cfg','seed','resolution','bucket','total_s')

def build(root):
    candidates=[]
    for p in sorted((root/'outputs').glob('*/result.json')):
        r=json.loads(p.read_text())
        if r.get('stage')=='generated_pending_visual_qa' and all((p.parent/f).is_file() for f in ('latents.safetensors','conditions.safetensors')):
            candidates.append((p.parent,r))
    entries=[];missing=[]
    for p in sorted((root/'gallery/cases').glob('*/result.json')):
        r=json.loads(p.read_text());source=p.parent/'original.png'
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest()!=r.get('input_sha256'):
            missing.append(dict(case=p.parent.name,reason='source hash mismatch'));continue
        matches=[d for d,q in candidates if all(q.get(k)==r.get(k) for k in MATCH)]
        if not matches:
            missing.append(dict(case=p.parent.name,reason='teacher latent/condition run unavailable'));continue
        d=matches[0]
        # Keep all variants of an identical source together; no patch leakage.
        # Any semantic duplicates with different hashes still need review before training.
        fold='heldout' if int(r['input_sha256'][:8],16)%5==0 else 'train'
        entries.append(dict(case=p.parent.name,source=str(source.relative_to(root)),run=str(d.relative_to(root)),
            source_sha256=r['input_sha256'],layers=r['num_layers'],bucket=r['bucket'],prompt=r['prompt'],fold=fold))
    return dict(scope='Small existing native gallery teacher corpus; may include incomplete layer separation. Not a generalization benchmark. Source-hash split requires semantic duplicate audit before training.',entries=entries,missing=missing)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=build(Path(__file__).resolve().parents[1]);a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
    print('matched',len(d['entries']),'missing',len(d['missing']))
    print([(x['case'],x['fold'],x['layers'],x['bucket']) for x in d['entries']])
    print(d['missing'])

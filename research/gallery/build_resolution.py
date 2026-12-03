"""Publish previously measured native-resolution and refinement comparisons."""
import hashlib,json,shutil
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'gallery/performance'
specs=[
 ('resolution-cafe-native','カフェ・3層：512 → 1024','cafe-3-bf16-512-s42','cafe-3-bf16-native-1024-s42','dit-native1024-compare','候補','目・髪・編み物・窓の雨が鮮明になる。一方で顔の形やハイライトが原画から変化し、隠れた背景のぼけ・残像は残る。',['前髪・横髪','人物','背景'],ROOT/'gallery/cases/cafe-hair/original.png'),
 ('resolution-cafe-refine','カフェ・3層：512 → 1024の2更新refine','cafe-3-bf16-512-s42','cafe-3-refined-1024-s42','dit-refine1024-compare','不採用','顔・目・手の形や細部がぼける。512生成からの追加2更新は速いが、品質改善にはならなかった。',['前髪・横髪','人物','背景'],ROOT/'gallery/cases/cafe-hair/original.png'),
 ('resolution-face-native','顔パーツ・6層：512 → 1024','cafe-face-6-bf16-512-s42','cafe-face-6-native1024-s42','cafe-face-1024-compare','不採用','顔の素体から髪の残留が減る一方、背景に大きく髪と頭部が残り、右側の髪は独立層から背景側へ移る。目・口に皮膚を含み、表情リグには不十分。',['髪','眉','目','口','顔の素体','背景'],ROOT/'inputs/cafe-face.png')]
def build():
 rows=[]
 for id,title,base,cand,report,status,note,names,source in specs:
  d=D/id;d.mkdir(exist_ok=True)
  a,b=[json.loads((ROOT/'outputs'/run/'result.json').read_text()) for run in (base,cand)]
  for k in ('input_sha256','prompt','seed','cfg','steps','num_layers','model','source_revision'):
   assert a[k]==b[k],(id,k)
  assert hashlib.sha256(source.read_bytes()).hexdigest()==a['input_sha256']
  assert len(names)==a['num_layers']
  shutil.copy2(source,d/'original.png')
  for mode,run,r in [('baseline',base,a),('candidate',cand,b)]:
   assert r['stage']=='generated_pending_visual_qa'
   for f in ['composite.png']+[f'layer-{i:02d}.png' for i in range(1,len(names)+1)]:
    src=ROOT/'outputs'/run/f
    assert Image.open(src).size==tuple(r['bucket'][::-1])
    shutil.copy2(src,d/(mode+'-'+f))
    assert hashlib.sha256(src.read_bytes()).digest()==hashlib.sha256((d/(mode+'-'+f)).read_bytes()).digest()
  def run_metrics(r):
   o=r.get('optimization') or {}
   return dict(size=r['bucket'][::-1],seconds=r['total_s'],peak=r['dit_peak_gib'],condition_included='llm_s' in r,updates=len(r.get('sampling_stats',{}).get('model_steps',[])) or None,stream=o.get('stream_dit') if r.get('optimization') else None,decode_peak=r.get('decode_peak_gib'))
  r=json.loads((ROOT/'research'/(report+'.json')).read_text())
  rows.append(dict(id=id,title=title,status=status,note=note,layer_names=names,baseline=run_metrics(a),candidate=run_metrics(b),combined_seconds=r['combined_seconds'],source_mae=[r['coarse_to_source_mae'],r['refined_to_source_mae']],alpha=[x.get('soft_alpha_iou',x.get('alpha_iou')) for x in r['layers']],alpha_kind='ソフトα IoU' if all('soft_alpha_iou' in x for x in r['layers']) else 'α IoU (閾値128)',refinement=bool(r.get('refinement'))))
 return rows

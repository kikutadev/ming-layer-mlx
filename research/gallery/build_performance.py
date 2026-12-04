"""Publish measured performance, with explicit scope and unchanged RGBA examples."""
from pathlib import Path
import json, shutil, statistics, hashlib, sys
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research'))
from layer_occlusion import layer_occlusion
from fixed_edit import fixed_edit_metrics
from gallery.build_resolution import build as build_resolution
R=ROOT/'research'; D=ROOT/'gallery/performance'; D.mkdir(exist_ok=True)
def read(n):return json.loads((R/(n+'.json')).read_text())
def pair(r,mode):return next(x for x in r if x['mode']==mode)
names={'cafe':'カフェ','greenhouse':'温室','poster':'ポスター','bbox':'室内小物','rigging':'11層リグ','rgba':'透明猫','portrait':'実写人物'}
e=read('encoder-matrix'); assert not e['failures']
enc=[]
for k,exact in e['exact'].items():
 row={'name':names[k],'exact':exact}
 for mode in ('resident','stream'):
  rs=[x for x in e['runs'] if x['case']==k and x['mode']==mode];assert len(rs)==2
  row[mode]={'seconds':statistics.median(x['elapsed_s'] for x in rs),'peak':statistics.median(x['process']['lifetime_peak_footprint_gib'] for x in rs)}
 enc.append(row)
d=read('dit-matrix');assert not d['failures']
dit=[]
for k,exact in d['exact'].items():
 rs=[x for x in d['runs'] if x['case']==k]
 a,b=pair(rs,'resident'),pair(rs,'stream_all')
 dit.append({'name':{'rgba512':'透明猫','bbox512':'室内小物','rigging512':'リグ','cafe1024':'カフェ'}[k],'resolution':a['resolution'],'layers':a['layers'],'tokens':a['joint_tokens'],'exact':exact,'resident':{'seconds':a['step_s'],'peak':a['dit_peak_gib']},'stream':{'seconds':b['step_s'],'peak':b['dit_peak_gib']}})
specs=[
 ('greenhouse','温室・3層','逐次読み込み','greenhouse-stream-all-compare','greenhouse-3-bf16-512-s42','greenhouse-3-stream-all-512-s42','同じRGBA','全レイヤーとlatentが一致。'),
 ('greenhouse-cache','温室・3層','逐次＋キャッシュ','greenhouse-stream-guarded-compare','greenhouse-3-stream-all-512-s42','greenhouse-3-stream-guarded-512-s42','候補','花の縁・衣装・背景色に小さな差。'),
 ('cafe-cache','カフェ・3層','常駐＋キャッシュ','dit-residual512-compare','cafe-3-bf16-512-s42','cafe-3-bf16-residualcache-512-s42','候補','毛束と色に小さな差。'),
 ('cafe-steps','カフェ・3層','20 → 12ステップ','cafe-euler20-vs12-compare','cafe-3-bf16-512-20step-s42','cafe-3-bf16-512-s42','候補','毛束・顔の見た目は概ね同等。背景補完のぼけは残る。常駐／逐次の違いがあるため速度比は参考値。'),
 ('greenhouse-euler8','温室・3層','12 → 8 Euler','speed-greenhouse-euler-8-compare','greenhouse-3-stream-all-512-s42','speed-greenhouse-euler-8-s42','候補','花・人物の形状を概ね維持。隠れた植物に差。別時点の時間比は参考値。'),
 ('greenhouse-euler6','温室・3層','12 → 6 Euler','speed-greenhouse-euler-6-compare','greenhouse-3-stream-all-512-s42','speed-greenhouse-euler-6-s42','候補','人物と花は概ね維持。隠れたベンチ・植物にぼけが増える。'),
 ('greenhouse-shift3','温室・3層','12 Euler → 6 Euler / shift 3','speed-greenhouse-euler-6-shift3-compare','greenhouse-3-stream-all-512-s42','speed-greenhouse-euler-6-shift3-s42','候補','6 step標準より前景・合成が12 stepに近い。隠れた背景のぼけは残る。'),
 ('greenhouse-shift-pair','温室・3層','6 Euler / shift 6 → 3','speed-greenhouse-shift6-vs3-compare','speed-greenhouse-euler-6-s42','speed-greenhouse-euler-6-shift3-s42','候補','更新回数は同じ。前景の基準一致度が向上する一方、原画とのRGB誤差は微増。'),
 ('greenhouse-ab2','温室・3層','12 Euler → 8 AB2','speed-greenhouse-ab2-8-compare','greenhouse-3-stream-all-512-s42','speed-greenhouse-ab2-8-s42','候補','人物・花の分離は概ね維持。隠れた植物に差。8ステップEulerより明確な画質優位なし。GPU競合あり。'),
 ('greenhouse-euler-ab2','温室・3層','8 Euler → 8 AB2','speed-greenhouse-euler-ab2-8-compare','speed-greenhouse-euler-8-s42','speed-greenhouse-ab2-8-s42','候補','同じ7実更新。AB2の明確な画質優位なし。GPU負荷が異なる。'),
 ('glass-euler8','香水・5層','12 → 8 Euler','speed-glass-perfume-euler-8-compare','gallery-glass-perfume-5-bf16-512-s42','speed-glass-perfume-euler-8-s42','候補','ラベル・キャップの独立性と背後補完を概ね維持。影反射と背景に差。ガラス内部4領域は両方式ともα255、別背景交換は不合格。候補はGPU競合あり、時間比は参考。'),
 ('poster-euler8','ポスター・6層','12 → 8 Euler','speed-poster-euler-8-compare','gallery-poster-6-bf16-512-s42','speed-poster-euler-8-s42','候補','3行の文字、ツリー線画、吊り飾り6個を保持。松の細針と半透明境界に差。背景に目立つ文字残留なし。GPU競合あり、時間比は参考。'),
 ('snow-euler8','雪国・5層','12 → 8 Euler','speed-snow-village-euler-8-compare','gallery-snow-village-5-bf16-512-s42','speed-snow-village-euler-8-s42','不採用','前景と村は概ね維持。森林に中央の家屋・前景の岩が残り、下辺や山の形も変化。6 step / shift3より改善するが、shiftも異なる。12 step版の置換はしない。'),
 ('snow-euler6-shift3','雪国・5層','12 Euler → 6 Euler / shift 3','speed-snow-village-euler-6-shift3-compare','gallery-snow-village-5-bf16-512-s42','speed-snow-village-euler-6-shift3-s42','不採用','再合成は近いが森林層に家屋・橋・雪道が重複。村層にも前景の岩・草が残り、山の透過境界がぼける。条件生成込みの基準と条件再利用の候補で時間比は参考。'),
 ('snow-cache','雪国・5層','常駐＋連続キャッシュ','speed-snow-village-guarded2-compare','gallery-snow-village-5-bf16-512-s42','speed-snow-village-bf16-guarded-s42','不採用','空の色が大幅に変化。山の輪郭・森林の分離も劣化。')]
full=[]
for id,title,method,report,base,cand,status,note in specs:
 r=read(report);dest=D/id;dest.mkdir(exist_ok=True)
 result=[]; timing=[]; settings=[]
 for mode,run in [('baseline',base),('candidate',cand)]:
  p=ROOT/'outputs'/run;m=json.loads((p/'result.json').read_text());assert m['stage']=='generated_pending_visual_qa'
  files=['composite.png']+[f'layer-{i:02d}.png' for i in range(1,m['num_layers']+1)]
  for f in files:
   out=dest/(mode+'-'+f);shutil.copy2(p/f,out);assert hashlib.sha256(out.read_bytes()).digest()==hashlib.sha256((p/f).read_bytes()).digest()
  timing.append('条件生成込み' if 'llm_s' in m else '条件生成済みから')
  opt=m.get('optimization',{}); stats=m.get('sampling_stats',{})
  settings.append(dict(solver=opt.get('solver','euler') if opt else None,shift=(opt.get('scheduler_shift') or 6) if opt else None,
      updates=len(stats['model_steps']) if 'model_steps' in stats else None,stream=opt.get('stream_dit',False) if opt else None,
      cfg_batch=opt.get('cfg_batch',False) if opt else None,cache_threshold=opt.get('block_cache_threshold',0) if opt else None,
      cfg_reuse=opt.get('cfg_reuse',1) if opt else None,dit_bits=opt.get('dit_bits'),
      decode_peak=m.get('decode_peak_gib'),decode_s=m.get('decode_s')))
  result.append({'size':m['bucket'][::-1],'layers':m['num_layers'],'steps':m['steps'],'cfg':m['cfg'],'seed':m['seed'],'input_sha':m['input_sha256'],'prompt':m['prompt']})
 assert all(result[0][k]==result[1][k] for k in result[0] if k!='steps'),id
 if result[0]['steps']!=result[1]['steps']:assert r['step_counts']==[result[0]['steps'],result[1]['steps']],id
 layer_names=['手前の花','人物','温室・背景'] if id.startswith('greenhouse') else ['前髪・横髪','人物','背景'] if id.startswith('cafe') else ['紙ラベル','金属キャップ','ガラス・液体・噴霧口','影・反射・集光','壁・石の台'] if id.startswith('glass') else ['文字','リボン・ヒイラギ','ツリー線画','吊り飾り','松の枝','写真背景'] if id.startswith('poster') else ['手前の木・雪草・岩','村・橋・道','森林','遠くの雪山','空']
 assert len(layer_names)==result[0]['layers']
 stacks=[[Image.open(dest/(mode+f'-layer-{i:02d}.png')).convert('RGBA') for i in range(1,result[0]['layers']+1)] for mode in ('baseline','candidate')]
 occlusion=layer_occlusion(*stacks)
 edits=fixed_edit_metrics(*stacks)
 full.append(dict(id=id,layer_names=layer_names,title=title,method=method,status=status,note=note,baseline=r['baseline'],candidate=r['candidate'],composite_mae=r['composite_rgb_mae'],layers=result[0]['layers'],size=result[0]['size'],steps=result[0]['steps'],candidate_steps=result[1]['steps'],timing=timing,settings=settings,source_mae=[r.get('baseline_to_source_mae'),r.get('candidate_to_source_mae')],seed=result[0]['seed'],alpha=[{'layer':x['layer'],'iou':x.get('alpha_iou'),'soft':x.get('soft_alpha_iou'),'premult_mae':x.get('premult_rgb_mae'),'alpha_mae':x.get('alpha_mae'),'edge_mae':x.get('fractional_edge_alpha_mae'),'background_mae':x.get('composite_over_background_rgb_mae'),'occlusion':occlusion[i],'fixed_edit':edits[i]} for i,x in enumerate(r['layers'])]))
solvers=[]
for label,run,comparison in [
 ('12 Euler','greenhouse-3-stream-all-512-s42',None),
 ('8 Euler','speed-greenhouse-euler-8-s42','speed-greenhouse-euler-8-compare'),
 ('8 AB2','speed-greenhouse-ab2-8-s42','speed-greenhouse-ab2-8-compare'),
 ('6 Euler (shift 6)','speed-greenhouse-euler-6-s42','speed-greenhouse-euler-6-compare'),
 ('6 Euler (shift 3)','speed-greenhouse-euler-6-shift3-s42','speed-greenhouse-euler-6-shift3-compare')]:
 m=json.loads((ROOT/'outputs'/run/'result.json').read_text())
 r=read(comparison or 'speed-greenhouse-euler-8-compare')
 solvers.append(dict(label=label,updates=len(m['sampling_stats']['model_steps']),seconds=m['total_s'],
  source_mae=r['candidate_to_source_mae'] if comparison else r['baseline_to_source_mae'],
  reference_mae=r['composite_rgb_mae'] if comparison else 0.,
  min_foreground_soft_iou=min(x['soft_alpha_iou'] for x in r['layers'][:2]) if comparison else 1.,
  background_mae=r['layers'][-1]['premult_rgb_mae'] if comparison else 0.))
quant=read('dit-dequant-bench')
stages=[]
for case in json.loads((ROOT/'gallery/cases.json').read_text()):
 r=json.loads((ROOT/'gallery/cases'/case['id']/'result.json').read_text())
 condition_keys=('vision_s','llm_s','connector_s')
 cond=sum(r[k] for k in condition_keys) if all(k in r for k in condition_keys) else None
 denoise=sum(r['step_s']);decode=r['decode_s'];load=r.get('dit_load_s',0)
 other=r['total_s']-denoise-decode-load-(cond or 0)
 assert other>=-0.01
 stages.append(dict(id=case['id'],name=case['title'],size=r['bucket'][::-1],layers=r['num_layers'],steps=r['steps'],condition_s=cond,denoise_s=denoise,load_s=load,decode_s=decode,other_s=max(other,0),total_s=r['total_s'],dit_peak=r['dit_peak_gib'],vae_peak=r.get('decode_peak_gib')))
ffn=read('dit-ffn-chunk-1024')
heads=read('attention-head-chunk')
def chunk_rows(modes):
 return [dict(chunk=int(k),seconds=v['median_s'],peak=v['median_extra_peak_gib'],exact=v['exact']) for k,v in modes.items()]
glass=[dict(steps=12,**read('gallery/glass-perfume-metrics'))]
if (R/'speed-glass-perfume-euler-8-metrics.json').is_file():
 glass.append(dict(steps=8,**read('speed-glass-perfume-euler-8-metrics')))
out={'host':'Apple M1 Max / 32GB / 32 GPU cores','stages':stages,'glass':glass,'chunks':{'ffn':chunk_rows(ffn['modes']),'ffn_shape':ffn['shape'],'attention':[dict(tokens=int(k),modes=chunk_rows(v)) for k,v in heads['cases'].items()]},'comic_control':read('gallery/comic-panel-control'),'comic_shadow':read('gallery/comic-shadow-recovery'),'visible_edit_browser':read('gallery/visible-edit-browser'),'resolution':build_resolution(),'vae':[{ 'name':name, 'size':r['bucket'][::-1], 'baseline':r['modes']['0']['decode'], 'candidate':r['modes']['eval_resnets']['decode']} for name,r in [('カフェ人物',read('vae-eval-cafe1024')),('透明猫',read('vae-eval-rgba1024'))]],'visible_target':read('visible-snow-forest-1-euler6-compare'),'visible_target_2':read('visible-snow-forest-2-euler6-compare'),'visible_target_2_12':read('visible-snow-forest-2-euler12-compare'),'visible_target_mask5':[read('visible-snow-mask5-6-compare'),read('visible-snow-mask5-8-compare')],'visible_budget':read('visible-token-budget'),'encoder':enc,'dit':dit,'full':full,'solvers':solvers,'quant':[{'mode':k,'seconds':v['median_s'],'relative_rmse':v['error']['relative_rmse']} for k,v in quant['modes'].items()]}
(D/'data.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print('published data:',len(enc),'encoder cases,',len(dit),'DiT cases,',len(full),'full comparisons,',len(out['quant']),'block modes')

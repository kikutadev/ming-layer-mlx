const $=id=>document.getElementById(id);
const time=s=>s.toFixed(2)+' s',mem=s=>s.toFixed(2)+' GiB',dur=s=>{const t=Math.round(s);return Math.floor(t/60)+'分'+String(t%60).padStart(2,'0')+'秒'};
const pair=(a,b,fmt)=>fmt(a)+' → '+fmt(b);
function row(parent,values){const tr=document.createElement('tr');for(const v of values){const td=document.createElement('td');if(v instanceof Node)td.append(v);else td.textContent=v;tr.append(td)}$(parent).append(tr)}
try{
 const res=await fetch('data.json',{cache:'no-cache'});if(!res.ok)throw Error('データ取得失敗');const d=await res.json();$('host').textContent=d.host;
 const shadow=d.comic_shadow;
 if(shadow){
  for(const [k,n] of [['kitten_shadow','猫の落ち影'],['yarn_shadow','毛糸の落ち影'],['unshadowed_floor','影のない床']])row('comic-shadow-rows',[n,shadow.baseline[k].luma_mae.toFixed(2)+' / 255',shadow.candidate[k].luma_mae.toFixed(2)+' / 255']);
  $('comic-shadow-metrics').textContent='全体RGB平均絶対誤差 '+shadow.source_rgb_mae.map(v=>v.toFixed(2)).join(' → ')+' / 255。CPU後処理 '+(shadow.median_s*1000).toFixed(1)+' ms（7回中央値、入出力・領域指定・既存Ming推論は含まない）。';
  function shadowView(){
   const m=$('comic-shadow-view').value;
   $('comic-shadow-left').src='../cases/comic-effects/'+(m==='original'?'original.png':'composite.png');
   $('comic-shadow-right').src='comic-shadow-recovery/'+(m==='shadow'?'shadow.png':'composite.png');
   $('comic-shadow-left-label').textContent=m==='original'?'原画':'4層の生出力';
   $('comic-shadow-right-label').textContent=m==='shadow'?'推定影RGBA':'後処理で影を追加';
  }
  $('comic-shadow-view').onchange=shadowView;shadowView();
 }
 for(const x of d.comic_control?.sizes||[])row('comic-control-rows',[x.size.join('×'),(1000*x.median_s).toFixed(1)+' ms',x.exact_recompose?'完全一致':'差あり']);
 for(const x of d.stages||[]){
  const a=document.createElement('a');a.href='../#'+x.id;a.textContent=x.name;
  row('stage-rows',[a,x.layers+' / '+x.size.join('×'),x.condition_s==null?'計測外':time(x.condition_s),dur(x.denoise_s),time(x.decode_s),time(x.load_s+x.other_s),dur(x.total_s),(100*x.denoise_s/x.total_s).toFixed(1)+'%']);
 }
 for(const x of d.full){
  const b=document.createElement('button');b.className='pick';b.textContent=x.title;b.onclick=()=>{$('experiment').value=x.id;selectExperiment();$('experiment').scrollIntoView({block:'center'})};const wrap=document.createElement('div');wrap.append(b);const sub=document.createElement('small');sub.textContent=x.method+' / '+x.size.join('×')+' / '+(x.steps===x.candidate_steps?x.steps:x.steps+' → '+x.candidate_steps)+' step';wrap.append(sub);
  const q=document.createElement('span');q.textContent=x.status;q.className=x.status==='不採用'?'bad':x.status==='同じRGBA'?'good':'';
  const measured=document.createElement('div');measured.textContent=pair(x.baseline.total_s,x.candidate.total_s,dur);const scope=document.createElement('small');scope.textContent=x.timing.join(' → ');measured.append(scope);
  row('full',[wrap,pair(x.baseline.denoise_s,x.candidate.denoise_s,dur),measured,pair(x.baseline.peak_gib,x.candidate.peak_gib,mem),q]);
  $('experiment').add(new Option(x.title+' — '+x.method,x.id))
 }
 if(d.solvers?.length){$('solver-section').hidden=false;for(const x of d.solvers)row('solver',[x.label,x.updates,dur(x.seconds),x.source_mae.toFixed(2)+' / 255',x.reference_mae.toFixed(2)+' / 255',(100*x.min_foreground_soft_iou).toFixed(2)+'%',x.background_mae.toFixed(2)+' / 255']);}
 for(const g of d.glass||[])for(const [k,name] of [['clear_left','ガラス左'],['clear_center','ガラス中央'],['clear_right','ガラス右'],['liquid','液体']]){
  const x=g.regions[k];row('glass-rows',[g.steps,name,(100*x.glass_alpha255_fraction).toFixed(2)+'%',x.glass_black_white_rgb_mae.toFixed(2)+' / 255']);
 }
 const target=d.visible_target;
 if(target){
  const options=[
   {id:'mask6',label:'全5層・6 step / shift3（可視αのみ）',data:d.visible_target_mask5?.[0],dir:'visible-snow-mask5-6',review:'候補：原画RGBを維持した固定構図の色編集。隠れたRGBは使わず、森林の可視領域を概ね保持。',bad:false},
   {id:'mask8',label:'全5層・8 step（可視αのみ）',data:d.visible_target_mask5?.[1],dir:'visible-snow-mask5-8',review:'候補：6 stepより可視マスクの基準一致度が改善。移動・除去用の完全分離ではない。',bad:false},
   {id:'1',label:'森林1層・6 step',data:target,dir:'visible-snow-forest',review:'不採用：森林の抽出指示に反して原画全体を不透明な1層で生成。',bad:true},
   {id:'2',label:'森林＋背景2層・6 step',data:d.visible_target_2,dir:'visible-snow-forest-2',review:'不採用：遠景の森林ではなく左右の前景樹木を抽出。',bad:true},
   {id:'2-12',label:'森林＋背景2層・12 step',data:d.visible_target_2_12,dir:'visible-snow-forest-2-12',review:'不採用：条件テンソルを固定して12 stepに増やしても近景の樹木を抽出。少ステップ化だけが原因ではない。後半GPU競合あり。',bad:true}
  ].filter(x=>x.data);
  function timingRow(name,x,iou,included){
   const total=document.createElement('div');total.textContent=dur(x.seconds);
   const scope=document.createElement('small');scope.textContent=included?'条件生成込み':'条件生成済みから';total.append(scope);
   row('target-times',[name,x.layers+'層 / '+x.steps,x.tokens.toLocaleString(),dur(x.denoise_s),total,mem(x.peak_gib),iou==null?'基準':(iou*100).toFixed(2)+'%']);
  }
  timingRow('全5層・12 step',target.baseline,null,true);
  for(const o of options){$('target-mode').add(new Option(o.label,o.id));timingRow(o.label,o.data.candidate,o.data.masks.soft_iou,o.data.candidate.condition_included??true);}
  function targetView(){
   const o=options.find(x=>x.id===$('target-mode').value),t=o.data,dir=o.dir;
   $('target-result').textContent=o.review;$('target-result').className='review'+(o.bad?' bad':'');
   $('target-metrics').textContent='基準可視マスクとのソフトα IoU '+(t.masks.soft_iou*100).toFixed(2)+'% / 基準に対する過剰α量 '+(t.masks.excess_fraction*100).toFixed(2)+'% / 未抽出α量 '+(t.masks.missed_fraction*100).toFixed(2)+'% / 編集後RGB差 '+t.edit_mae.toFixed(2)+' / 255';
   $('target-native').hidden=!t.native_edit;
   if(t.native_edit){$('target-native-link').href=dir+'/native-candidate-edit.png';$('target-native-metrics').textContent=t.native_edit.size.join('×')+'・基準編集との差 '+t.native_edit.edit_mae.toFixed(3)+' / 255。マスク0の原画画素は完全一致。';}
   const mode=$('target-view').value;const [ref,cand,left,right]=mode==='raw'?['source.png','candidate-rgba.png','原画（出力解像度）','生RGBA']:mode==='mask'?['reference-mask.png','candidate-mask.png','5層から算出した森林可視α','候補の可視α']:['reference-edit.png','candidate-edit.png','5層の基準マスクで編集','候補の可視マスクで編集'];
   $('target-ref').src=dir+'/'+ref;$('target-cand').src=dir+'/'+cand;$('target-ref-label').textContent=left;$('target-cand-label').textContent=right;
  }
  $('target-mode').onchange=targetView;$('target-view').onchange=targetView;targetView();
 }
 for(const x of d.visible_edit_browser?.rows||[]){
  const a=document.createElement('a');a.href='../#'+x.id;a.textContent=(d.stages.find(y=>y.id===x.id)?.name||x.id)+' / '+x.layer_name;
  row('visible-edit-rows',[a,x.size.join('×'),x.median_ms.toFixed(1)+' ms',x.zero_alpha_pixels.toLocaleString(),x.zero_alpha_changed_pixels.toLocaleString()]);
 }
 for(const x of d.visible_budget?.cases||[])row('visible-budget',[x.name,x.layers,x.no_halo.image_tokens.toLocaleString(),x.no_halo.patches.toLocaleString(),(100*x.no_halo.image_fraction).toFixed(2)+'%',(100*x.halo16.image_fraction).toFixed(2)+'%']);
 const resOptions=d.resolution||[];
 for(const x of resOptions){
  $('resolution-choice').add(new Option(x.title,x.id));
  const timing=document.createElement('div');
  timing.textContent=pair(x.baseline.seconds,x.candidate.seconds,dur);
  const scope=document.createElement('small');
  scope.textContent=(x.baseline.condition_included?'条件込み':'条件済み')+' → '+(x.candidate.condition_included?'条件込み':'条件済み')+(x.refinement?' / 512から合計 '+dur(x.combined_seconds):'');timing.append(scope);
  row('resolution-rows',[x.title,pair(x.baseline.size,x.candidate.size,v=>v.join('×')),timing,pair(x.baseline.peak,x.candidate.peak,mem),pair(...x.source_mae,v=>v.toFixed(2)),x.status]);
 }
 function resShow(){
  const x=resOptions.find(x=>x.id===$('resolution-choice').value);if(!x)return;
  const v=$('resolution-layer').value;
  for(const [mode,id] of [['baseline','res-base'],['candidate','res-cand']]){
   $(id).src=x.id+'/'+(v==='original.png'?v:mode+'-'+v);
   $(id).style.background=$('resolution-bg').value;
  }
  $('res-base-label').textContent=v==='original.png'?'原画':x.baseline.size.join('×');
  $('res-cand-label').textContent=v==='original.png'?'原画':x.candidate.size.join('×')+(x.refinement?' / 追加2更新':'');
  $('res-note').textContent=x.status+'：'+x.note;
  $('res-note').className='review'+(x.status==='不採用'?' bad':'');
  const n=Number(v.match(/^layer-(\d+)/)?.[1])-1;
  $('res-metric').textContent=Number.isInteger(n)&&x.alpha[n]!=null?x.alpha_kind+'：'+(100*x.alpha[n]).toFixed(2)+'%':'原画との平均RGB差：'+pair(...x.source_mae,v=>v.toFixed(2))+' / 255';
 }
 function resSelect(){
  const x=resOptions.find(x=>x.id===$('resolution-choice').value);if(!x)return;
  $('resolution-layer').replaceChildren(new Option('再合成','composite.png'),new Option('原画','original.png'),...x.layer_names.map((n,i)=>new Option(n,'layer-'+String(i+1).padStart(2,'0')+'.png')));resShow();
 }
 if(resOptions.length){$('resolution-choice').onchange=resSelect;$('resolution-layer').onchange=resShow;$('resolution-bg').onchange=resShow;resSelect();}
 for(const x of d.vae||[])row('vae-rows',[x.name+' / '+x.size.join('×'),pair(x.baseline.seconds,x.candidate.seconds,time),pair(x.baseline.peak_gib,x.candidate.peak_gib,mem),x.candidate.rgba_exact?'完全一致':'差あり']);
 for(const x of d.chunks?.ffn||[])row('chunk-rows',['FFN / '+d.chunks.ffn_shape[1].toLocaleString(),x.chunk?x.chunk+' tokens':'無分割',time(x.seconds),mem(x.peak),x.exact?'完全一致':'差あり']);
 for(const g of d.chunks?.attention||[])for(const x of g.modes)row('chunk-rows',['Attention / '+g.tokens.toLocaleString(),x.chunk?x.chunk+' heads':'無分割',time(x.seconds),mem(x.peak),x.exact?'完全一致':'差あり']);
 for(const x of d.dit)row('dit',[x.name,x.resolution+' / '+x.layers+'層',x.tokens.toLocaleString(),pair(x.resident.seconds,x.stream.seconds,time),pair(x.resident.peak,x.stream.peak,mem),x.exact?'完全一致':'差あり']);
 for(const x of d.encoder)row('encoder',[x.name,pair(x.resident.seconds,x.stream.seconds,time),pair(x.resident.peak,x.stream.peak,mem),x.exact?'完全一致':'差あり']);
 const base=d.quant.find(x=>x.mode==='bf16').seconds;
 for(const x of d.quant)row('quant',[x.mode,time(x.seconds),(base/x.seconds).toFixed(2)+'×',(x.relative_rmse*100).toFixed(3)+'%']);
 let selected;
 const layerFile=i=>'layer-'+String(i).padStart(2,'0')+'.png';
 function showStack(omitted,recolor){
  for(const mode of ['baseline','candidate']){
   const stack=$(mode+'-stack');
   stack.style.aspectRatio=selected.size.join(' / ');
   stack.style.background=$('background').value;
   stack.replaceChildren();
   for(let i=selected.layers;i>=1;i--){
    if(i===omitted)continue;
    const img=document.createElement('img');
    img.alt='';if(i===recolor)img.style.filter='grayscale(1)';img.src=selected.id+'/'+mode+'-'+layerFile(i);
    img.onerror=()=>{$('error').textContent='レイヤー画像の読み込みに失敗しました。'};
    stack.append(img);
   }
   $(mode).hidden=true;stack.hidden=false;
  }
  if(recolor){
   const m=selected.alpha[recolor-1].fixed_edit;
   const n=v=>v==null?'対象なし':v.toFixed(2)+' / 255';
   $('quality').textContent=selected.layer_names[recolor-1]+' を無彩色化（位置・α固定）。編集後の合成RGB差：'+n(m.edited_composite_mae)+' / 色変更差分の誤差：'+n(m.edit_delta_mae)+' / 可視量で正規化：'+n(m.edit_delta_visible_normalized);
   showOcclusion(selected.alpha[recolor-1]);
  }else $('quality').textContent=selected.layer_names[omitted-1]+' を除去。残りのレイヤーを背面から重ねた表示（追加生成・補正なし）。';
 }
 function showOcclusion(x){
  const o=x?.occlusion;
  const fmt=(v,percent)=>v==null?'対象なし':(percent?(v*100).toFixed(2)+'%':v.toFixed(2)+' / 255');
  $('occlusion').textContent=o?'基準の可視部 α IoU：'+fmt(o.visible_soft_alpha_iou,true)+' / 遮蔽部：'+fmt(o.occluded_soft_alpha_iou,true)+' ｜ RGB差 可視：'+fmt(o.visible_premult_rgb_error,false)+' / 遮蔽：'+fmt(o.occluded_premult_rgb_error,false):'';
 }
 function show(){showOcclusion(null);const f=$('layer').value;if(f.startsWith('omit:')){showStack(Number(f.slice(5)),0);return}if(f.startsWith('gray:')){showStack(0,Number(f.slice(5)));return}for(const mode of ['baseline','candidate']){$(mode).hidden=false;$(mode+'-stack').hidden=true;$(mode+'-stack').replaceChildren()}$('baseline').src=selected.id+'/baseline-'+f;$('candidate').src=selected.id+'/candidate-'+f;$('baseline').style.background=$('background').value;$('candidate').style.background=$('background').value;const i=$('layer').selectedIndex-1;const x=selected.alpha[i];showOcclusion(x);$('quality').textContent=i<0?'基準との合成RGB平均絶対誤差：'+selected.composite_mae.toFixed(2)+' / 255':('α≥128の重なり（IoU）：'+(x.iou*100).toFixed(2)+'%'+(x.soft==null?'':' / ソフトα IoU：'+(x.soft*100).toFixed(2)+'%')+(x.premult_mae==null?'':' / 透過考慮RGB平均誤差：'+x.premult_mae.toFixed(2)+' / 255')+(x.edge_mae==null?'':' / 半透明境界のα平均誤差：'+x.edge_mae.toFixed(2)+' / 255')+(!x.background_mae?'':' / 暗・明背景RGB差：'+x.background_mae.dark.toFixed(2)+' / '+x.background_mae.light.toFixed(2)+' (0–255)'))}
 function showSettings(){
  $('settings').replaceChildren();
  const a=selected.settings||[];
  if(a.length!==2)return;
  const val=(v,fmt)=>v==null?'未記録':fmt(v);
  const pairs=[
   ['積分法 / shift',x=>val(x.solver,v=>v+' / '+x.shift)],
   ['有効DiT更新',x=>val(x.updates,String)],
   ['DiT重み / 読込',x=>val(x.stream,v=>(x.dit_bits?'Q'+x.dit_bits:'BF16')+' / '+(v?'逐次':'常駐'))],
   ['CFG評価',x=>val(x.cfg_batch,v=>(v?'バッチ':'逐次')+' / 再利用間隔 '+x.cfg_reuse)],
   ['残差キャッシュ閾値',x=>val(x.cache_threshold,v=>v?String(v):'無効')],
   ['復号時間',x=>val(x.decode_s,time)],
   ['復号MLXピーク',x=>val(x.decode_peak,mem)]
  ];
  for(const [label,fmt] of pairs)row('settings',[label,...a.map(fmt)]);
  row('settings',['計測区間',...selected.timing]);
  row('settings',['原画とのRGB平均誤差',...(selected.source_mae||[null,null]).map(x=>val(x,v=>v.toFixed(2)+' / 255'))]);
 }
 function selectExperiment(){selected=d.full.find(x=>x.id===$('experiment').value);$('layer').replaceChildren(new Option('再合成','composite.png'));const isolated=document.createElement('optgroup');isolated.label='個別RGBA';const removal=document.createElement('optgroup');removal.label='指定レイヤーを除去';const recolor=document.createElement('optgroup');recolor.label='固定構図・無彩色化';for(let i=1;i<=selected.layers;i++){const name=selected.layer_names?.[i-1]||'レイヤー '+i;isolated.append(new Option(name,layerFile(i)));removal.append(new Option(name+' を除去','omit:'+i));recolor.append(new Option(name+' を無彩色化','gray:'+i))}$('layer').append(isolated,removal,recolor);$('review').textContent=selected.status+'：'+selected.note;$('review').className='review '+(selected.status==='不採用'?'bad':'');$('baseline-label').textContent='BF16 基準 · '+selected.steps+' step';$('candidate-label').textContent=selected.method+' · '+selected.candidate_steps+' step';showSettings();show()}
 $('experiment').onchange=selectExperiment;$('layer').onchange=show;$('background').onchange=show;selectExperiment();
 document.documentElement.dataset.ready='true';
}catch(e){$('error').textContent=String(e)}

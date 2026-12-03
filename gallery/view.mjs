import {visibleMask,renderOriginalHue} from './visible-mask.mjs';
const $=id=>document.getElementById(id);
const root='./cases/',canvas=$('canvas'),ctx=canvas.getContext('2d');
let data,original,layers=[],selected=0,mode='composite',camera=0,margin=0,drag=null,ready=false,token=0;
const load=src=>new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(Error(src));img.src=src});
function draw(){
 if(!ready)return;
 const sourceMode=mode==='original'||mode==='bbox'||mode==='visible'||mode==='mask';
 const w=sourceMode?original.naturalWidth:data.width,h=sourceMode?original.naturalHeight:data.height;
 const pad=mode==='composite'?Math.round(w*margin):0;
 if(canvas.width!==w+2*pad||canvas.height!==h+2*pad){canvas.width=w+2*pad;canvas.height=h+2*pad;canvas.style.setProperty('--aspect',canvas.width/canvas.height)}
 ctx.clearRect(0,0,canvas.width,canvas.height);
 canvas.style.setProperty('--native-width',canvas.width+'px');$('view-size').textContent=canvas.width+' × '+canvas.height;
 if(mode==='visible'||mode==='mask'){
  const l=layers[selected];
  if(!l.visibleMask)l.visibleMask=visibleMask(layers.map(x=>x.img),selected);
  if(mode==='mask'){
   // Display visible alpha as grayscale without depending on generated RGB.
   ctx.fillStyle='#000';ctx.fillRect(0,0,w,h);
   const m=document.createElement('canvas');m.width=l.visibleMask.width;m.height=l.visibleMask.height;
   const g=m.getContext('2d');g.drawImage(l.visibleMask,0,0);g.globalCompositeOperation='source-in';g.fillStyle='#fff';g.fillRect(0,0,m.width,m.height);
   ctx.drawImage(m,0,0,w,h);
  }else renderOriginalHue(ctx,original,l.visibleMask,l.sourceHue||0);return;
 }
 if(mode==='original'||mode==='bbox'){
  ctx.drawImage(original,0,0,w,h);
  if(mode==='bbox'&&data.boxes?.[selected]){
   const [x0,y0,x1,y1]=data.boxes[selected].map((v,i)=>v*(i%2?h:w)/1000);
   ctx.save();ctx.fillStyle='rgba(26,32,30,.24)';ctx.beginPath();ctx.rect(0,0,w,h);ctx.rect(x0,y0,x1-x0,y1-y0);ctx.fill('evenodd');
   ctx.strokeStyle='#fff';ctx.lineWidth=Math.max(2,w/220);ctx.strokeRect(x0,y0,x1-x0,y1-y0);ctx.strokeStyle='#276a50';ctx.lineWidth=Math.max(1,w/440);ctx.strokeRect(x0,y0,x1-x0,y1-y0);ctx.restore();
  }
  return
 }
 for(let i=layers.length-1;i>=0;i--){
  const l=layers[i];if(mode==='solo'?i!==selected:!l.visible)continue;
  let z=1,dx=0;
  if(mode==='composite'&&camera){z=1.065;dx=Number(data.depth[i]||0)*camera*.025*w;}
  ctx.globalAlpha=l.opacity;
  // Cache hue-edited textures; the original RGBA stays byte-identical.
  if(l.hue&&!l.filtered){const c=document.createElement('canvas');c.width=w;c.height=h;const cctx=c.getContext('2d');cctx.filter='hue-rotate('+l.hue+'deg)';cctx.drawImage(l.img,0,0);l.filtered=c;}
  const ox=pad+l.x+(1-z)*w/2+dx,oy=pad+l.y+(1-z)*h/2;
  ctx.save();
  if(l.angle&&data.pivots?.[i]){
   const [px,py]=data.pivots[i],x=ox+px*w*z,y=oy+py*h*z;
   ctx.translate(x,y);ctx.rotate(l.angle*Math.PI/180);ctx.translate(-x,-y);
  }
  ctx.drawImage(l.hue?l.filtered:l.img,ox,oy,w*z,h*z);
  ctx.restore();
 }
 ctx.globalAlpha=1;
}
function modeControls(){
 const fixed=mode==='visible'||mode==='mask';
 $('camera-control').hidden=fixed||!data.depth.some(v=>v!==0);
 $('rotation-control').hidden=fixed||!data.pivots?.[selected];
 $('opacity-control').hidden=fixed;
 $('hue').disabled=mode==='mask';
 $('hint').textContent=mode==='mask'?'白は可視αが1、黒は0。前面レイヤーの遮蔽を差し引いた編集用マスクです。原画サイズに拡大表示。':fixed?'選択レイヤーの可視αで原画を色相編集します。位置・α・他の層は固定。再生成RGBは使いません。':'レイヤーを選択してドラッグすると移動できます。';
}
function setMode(m){if(!ready)return;mode=m;$('hue').value=m==='visible'?(layers[selected].sourceHue||0):layers[selected].hue;document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===m)));modeControls();draw()}
function update(){
 for(let i=0;i<layers.length;i++){const l=layers[i];l.select.setAttribute('aria-current',String(i===selected));l.eye.setAttribute('aria-pressed',String(l.visible));l.eye.textContent=l.visible?'●':'○'}
 modeControls();$('rotation').value=layers[selected].angle;$('rotation-value').value=layers[selected].angle+'°';$('opacity').value=Math.round(layers[selected].opacity*100);$('hue').value=mode==='visible'?(layers[selected].sourceHue||0):layers[selected].hue;draw()
}
function reset(){layers.forEach(l=>Object.assign(l,{x:0,y:0,visible:true,opacity:1,hue:0,angle:0,filtered:null,sourceHue:0}));camera=0;margin=0;$('camera').value=0;selected=0;setMode('composite');update()}
async function open(id){
 const t=++token;ready=false;drag=null;document.documentElement.dataset.ready='false';$('error').textContent='';
 const base=root+encodeURIComponent(id)+'/';
 const d=await fetch(base+'case.json',{cache:'no-cache'}).then(r=>{if(!r.ok)throw Error('Case unavailable');return r.json()});
 const [r,o,...ims]=await Promise.all([fetch(base+'result.json').then(r=>r.json()),load(base+'original.png'),...d.files.map(f=>load(base+f))]);
 if(t!==token)return;
 data=d;$('bbox-mode').hidden=!d.boxes;$('camera-control').hidden=!d.depth.some(v=>v!==0);original=o;canvas.width=d.width;canvas.height=d.height;canvas.style.setProperty("--aspect",d.width/d.height);layers=[];$('layers').replaceChildren();$('operations').replaceChildren();
 $('name').textContent=d.title;$('category').textContent=d.category;$('purpose').textContent=d.purpose;$('timing').textContent='計測範囲：'+d.timing;
 $('findings').replaceChildren(...d.findings.map(f=>{const tr=document.createElement('tr');for(const [i,v] of [f.item,f.result,f.detail].entries()){const td=document.createElement(i===0?'th':'td');if(i===0)td.scope='row';if(i===1)td.className='verdict';td.textContent=v;tr.append(td)}return tr}));
 $('count').textContent=d.num_layers;$('source').textContent=d.source;if(d.source_url){const a=document.createElement('a');a.href=d.source_url;a.textContent=' 参照原画';a.rel='noopener noreferrer';a.target='_blank';$('source').append(a);}$('prompt').textContent=r.prompt;$('json').href=base+'result.json';$('zip').href=base+'layers.zip';$('ora').hidden=!d.ora;if(d.ora)$('ora').href=base+d.ora;
 const secs=Math.round(d.seconds),duration=Math.floor(secs/60)+'分'+String(secs%60).padStart(2,'0')+'秒';
 const metrics=[['生成時間',duration],['拡散処理ピークメモリ（MLX）',d.peak.toFixed(2)+' GiB'],['出力解像度',d.width+' × '+d.height+' px'],['生成レイヤー',d.num_layers+'枚'],['再合成RGB平均誤差',d.mae.toFixed(2)+' / 255']];
 function pairs(el,items){el.replaceChildren(...items.flatMap(([k,v])=>{const a=document.createElement('dt'),b=document.createElement('dd');a.textContent=k;b.textContent=v;return [a,b]}))}
 pairs($('metrics'),metrics);
 pairs($('conditions'),[['実行環境','Apple M1 Max / 32GB'],['モデル',r.model],['拡散モデル精度',r.optimization?.dit_bits?'Q'+r.optimization.dit_bits:'BF16'],['解像度設定',r.resolution],['ステップ数',d.steps],['CFG',r.cfg],['seed',d.seed],['重み読み込み',r.optimization?.stream_dit?'逐次':'常駐'],['近似キャッシュ',r.optimization?.block_cache_threshold>0?'あり':'なし']]);
 ims.forEach((img,i)=>{const row=document.createElement('div');row.className='layer';const b=document.createElement('button'),eye=document.createElement('button'),thumbnail=document.createElement('img'),n=document.createElement('span');thumbnail.src=img.src;thumbnail.alt='';n.textContent=d.layers[i];b.append(thumbnail,n);eye.className='eye';eye.setAttribute('aria-label',d.layers[i]+'の表示');row.append(b,eye);$('layers').append(row);const l={img,x:0,y:0,visible:true,opacity:1,hue:0,angle:0,filtered:null,select:b,eye};layers.push(l);b.onclick=()=>{selected=i;update()};eye.onclick=()=>{l.visible=!l.visible;setMode('composite');update()}});
 for(const op of d.operations){const b=document.createElement('button');b.textContent=op.label;b.onclick=()=>{reset();for(const i of op.hide||[])layers[i].visible=false;margin=op.margin||0;if(op.camera!==undefined){camera=op.camera;$('camera').value=Math.round(camera*100);}if(op.rotate){for(const [i,a] of op.rotate)layers[i].angle=a;selected=op.rotate[0][0];}if(op.move)for(const [i,x,y] of op.move){layers[i].x=x*d.width;layers[i].y=y*d.height;}if(op.hue){const [i,v]=op.hue;selected=i;layers[i].hue=v;layers[i].filtered=null;}if(op.solo!==undefined){selected=op.solo;setMode('solo');}update()};$('operations').append(b)}
 ready=true;$('case').hidden=false;reset();document.querySelectorAll('.case-card').forEach(a=>a.setAttribute('aria-current',String(a.dataset.id===id)));document.documentElement.dataset.ready='true';
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mode));$('reset').onclick=reset;
$('native-view').onclick=()=>{const b=$('native-view'),v=b.getAttribute('aria-pressed')!=='true';b.setAttribute('aria-pressed',String(v));$('stage').classList.toggle('native',v);};
$('camera').oninput=e=>{camera=+e.target.value/100;setMode('composite')};$('opacity').oninput=e=>{layers[selected].opacity=+e.target.value/100;draw()};
$('rotation').oninput=e=>{layers[selected].angle=+e.target.value;margin=data.rotateMargin||0;$('rotation-value').value=e.target.value+'°';setMode('composite')};
$('hue').oninput=e=>{const l=layers[selected];if(mode==='visible')l.sourceHue=+e.target.value;else{l.hue=+e.target.value;l.filtered=null;}draw()};
$('bg').onchange=e=>{const v=e.target.value;$('stage').style.backgroundImage=v==='checker'?'':'none';$('stage').style.backgroundColor=v==='checker'?'':v};
function pt(e){const b=canvas.getBoundingClientRect();return [(e.clientX-b.x)*canvas.width/b.width,(e.clientY-b.y)*canvas.height/b.height]}
canvas.onpointerdown=e=>{if(!ready||mode==='original'||mode==='bbox'||mode==='visible'||mode==='mask')return;drag={i:selected,p:pt(e),x:layers[selected].x,y:layers[selected].y};canvas.setPointerCapture(e.pointerId);canvas.style.cursor='grabbing'};
canvas.onpointermove=e=>{if(!drag||!ready)return;const p=pt(e),l=layers[drag.i];l.x=drag.x+p[0]-drag.p[0];l.y=drag.y+p[1]-drag.p[1];draw()};
canvas.onpointerup=canvas.onpointercancel=()=>{drag=null;canvas.style.cursor='grab'};
$('export').onclick=()=>{if(!ready)return;canvas.toBlob(b=>{const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=data.id+'-edit.png';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)},'image/png')};
window.galleryQA={state:()=>({ready,mode,camera,margin,id:data?.id,layers:layers.map(({x,y,visible,opacity,hue,angle})=>({x,y,visible,opacity,hue,angle})),size:[canvas.width,canvas.height]}),pixels:()=>canvas.toDataURL()};
const fail=e=>{$('error').textContent=String(e)};
fetch('./cases.json',{cache:'no-cache'}).then(r=>r.json()).then(async list=>{$('case-total').textContent=list.length+'事例';for(const d of list){const a=document.createElement('a');a.className='case-card';a.href='#'+d.id;a.dataset.id=d.id;const im=document.createElement('img');im.src=root+d.id+'/cover.webp';im.alt=d.title;const body=document.createElement('div'),title=document.createElement('strong'),sub=document.createElement('small');title.textContent=d.title;sub.textContent=d.category;body.append(title,sub);a.append(im,body);a.onclick=e=>{e.preventDefault();history.replaceState(null,'','#'+d.id);open(d.id).catch(fail)};$('cards').append(a)}const id=list.some(d=>d.id===location.hash.slice(1))?location.hash.slice(1):list[0].id;await open(id)}).catch(fail);

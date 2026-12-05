const mount=document.getElementById('cases');
const el=(tag,text,cls)=>{const e=document.createElement(tag);if(text)e.textContent=text;if(cls)e.className=cls;return e};
async function main(){
 const response=await fetch('cases.json');if(!response.ok)throw Error('比較データを取得できません');
 const cases=await response.json();
 for(const item of cases){
  const section=el('section',null,'compare-section');section.id=item.id;
  section.append(el('h2',item.title),el('p',item.note,'note'));
  const bar=el('div',null,'selectbar'),label=el('label','レイヤー '),sel=el('select');sel.setAttribute('aria-label',item.title+' レイヤー');
  item.parts.forEach((p,i)=>{const opt=el('option',p.label);opt.value=i;sel.append(opt)});
  label.append(sel);const link=el('a',item.id==='witch'?'公式Space':'公式モンタージュ全体');link.href=item.reference;link.target='_blank';link.rel='noopener';bar.append(label,link);
  const grid=el('div',null,'compare-grid');grid.style.setProperty('--cols',item.columns.length);grid.style.setProperty('--ratio',item.id==='interior-bbox'?'4/3':item.id==='poster'?'448/544':item.id==='rigging'?'3/4':'2/3');
  const figures=item.columns.map(col=>{const fig=el('figure'),caption=el('figcaption',col.label),preview=el('div',null,'preview');fig.append(caption,preview);grid.append(fig);return preview});
  function render(){const part=item.parts[Number(sel.value)];let i=0;
   item.columns.forEach((col,j)=>{const box=figures[j];box.replaceChildren();
    if(col.kind==='missing'){box.classList.add('missing');box.append(el('span','公式CUDA出力なし（GPU枠不足）'));return}
    const src=col.path||col.base+part.files[i++];const a=el('a'),img=el('img');a.href=src;a.target='_blank';a.rel='noopener';img.src=src;img.alt=col.label+'：'+(col.path?'原画':part.label);img.loading='lazy';a.append(img);box.append(a);
   });
  }
  sel.addEventListener('change',render);section.append(bar,grid);mount.append(section);render();
 }
}
main().catch(e=>document.getElementById('error').textContent=e.message);

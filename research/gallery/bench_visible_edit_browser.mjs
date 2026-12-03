// Run from repo: ego-browser nodejs < research/gallery/bench_visible_edit_browser.mjs
// Output is JSON on stdout; redirect to a new file when repeating the benchmark.
const task=await taskSpace("Ming Layer MLX visible edit benchmark");
const page=task.page("p1");
try{
 await page.goto("https://ming-case-gallery.living-illustration.pages.dev/");
 await page.waitForFunction(()=>document.documentElement.dataset.ready==="true",undefined,{timeout:10000});
 const cases=[["greenhouse",1],["cafe-hair",0],["poster",2],["interior-bbox",0],["robot-front",0],["snow-village",2],["glass-perfume",0]];
 const rows=[];
 for(const [id,index] of cases){
  await page.evaluate(id=>document.querySelector('.case-card[data-id="'+id+'"]').click(),id);
  await page.waitForFunction(id=>document.documentElement.dataset.ready==="true"&&window.galleryQA.state().id===id,id,{timeout:10000});
  const row=await page.evaluate(async({id,index})=>{
   const canvas=document.querySelector("#canvas"),ctx=canvas.getContext("2d");
   const c=document.querySelectorAll("#layers .layer > button:first-child")[index];c.click();
   const click=m=>document.querySelector('[data-mode="'+m+'"]').click(),hue=document.querySelector("#hue");
   const set=v=>{hue.value=v;hue.dispatchEvent(new Event("input"))};
   click("original");const w=canvas.width,h=canvas.height,original=ctx.getImageData(0,0,w,h).data;
   click("visible");
   const {visibleMask}=await import("./visible-mask.mjs");
   const images=[...document.querySelectorAll("#layers img")];await Promise.all(images.map(x=>x.decode()));
   const mask=visibleMask(images,index),scaled=document.createElement("canvas");scaled.width=w;scaled.height=h;
   const mctx=scaled.getContext("2d");mctx.drawImage(mask,0,0,w,h);
   const a=mctx.getImageData(0,0,w,h).data;
   set(90);const edited=ctx.getImageData(0,0,w,h).data;
   let zero=0,unchanged=0,changed=0,leaks=0;
   for(let i=0;i<original.length;i+=4){
    const same=original[i]===edited[i]&&original[i+1]===edited[i+1]&&original[i+2]===edited[i+2]&&original[i+3]===edited[i+3];
    if(a[i+3]===0){zero++;if(!same)leaks++;}
    if(same)unchanged++;else changed++;
   }
   const samples=[];
   for(let i=0;i<9;i++){const t=performance.now();set((i%2)?60:120);ctx.getImageData(0,0,w,h);samples.push(performance.now()-t);}
   const sorted=[...samples].sort((a,b)=>a-b);
   set(0);
   return {id,layer:index+1,layer_name:c.innerText,size:[w,h],median_ms:sorted[4],samples_ms:samples,zero_alpha_pixels:zero,changed_pixels:changed,unchanged_pixels:unchanged,zero_alpha_changed_pixels:leaks};
  },{id,index});
  if(row.zero_alpha_changed_pixels||!row.changed_pixels)throw Error(JSON.stringify(row));
  rows.push(row);
 }
 console.log(JSON.stringify({scope:"Ego Chromium on M1 Max, warmed hue change plus full canvas getImageData readback, 9 alternating samples. Excludes inference, network, image decode and first mask construction. Zero-alpha comparisons use scaled canvas mask and browser-decoded source RGB. Not segmentation ground truth.",rows},null,2));
}finally{await task.finish({keep:[]})}

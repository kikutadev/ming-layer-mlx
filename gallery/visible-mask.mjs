// Fixed-position editing: only the original RGB and visible alpha are used.
// Upper layers are subtracted in native generation coordinates before scaling.
export function visibleMask(images,index){
 const w=images[index].naturalWidth,h=images[index].naturalHeight;
 const c=document.createElement('canvas');c.width=w;c.height=h;
 const ctx=c.getContext('2d');ctx.drawImage(images[index],0,0);
 ctx.globalCompositeOperation='destination-out';
 for(let i=0;i<index;i++)ctx.drawImage(images[i],0,0);
 return c;
}
export function renderOriginalHue(ctx,original,mask,hue){
 const w=original.naturalWidth,h=original.naturalHeight;
 ctx.clearRect(0,0,w,h);ctx.drawImage(original,0,0);
 if(!hue)return;
 const c=document.createElement('canvas');c.width=w;c.height=h;
 const edit=c.getContext('2d');edit.filter='hue-rotate('+hue+'deg)';
 edit.drawImage(original,0,0);edit.filter='none';
 edit.globalCompositeOperation='destination-in';
 edit.drawImage(mask,0,0,w,h);
 ctx.drawImage(c,0,0);
}

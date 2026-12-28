'use strict';
const ratios=['original','free','custom','19:6','16:9','9:16','3:2','2:3','4:3','3:4','4:5','1:1','2.39:1','21:9'];
const captions={original:'原始比例',free:'自由',custom:'自定义',current:'各自构图',full:'全幅'};
const titleOf=k=>captions[k]||k,clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
const fresh=()=>({turn:0,angle:0,flipX:false,flipY:false,active:'original',custom:[5,4],rects:{},fits:{},fit:'crop'});
let cfg=fresh(),rect=[0,0,1,1],frameVersion=0,sourceLong=1,cropDrag=null,inverse=new DOMMatrix();
function openLayout(data){
 cfg={...fresh(),...JSON.parse(JSON.stringify(data||{}))};
 cropDrag=null;rect=defaultRect();paintControls();fetchFrame()
}
function shape(){
 const item=current(),q=cfg.turn%2,w=q?item.h:item.w,h=q?item.w:item.h;
 const rad=Math.abs(cfg.angle)*Math.PI/180;
 const k=1/(Math.cos(rad)+Math.sin(rad)*Math.max(w/h,h/w));
 return {w,h,k,r:w/h}
}
function targetAspect(){
 const key=cfg.active;
 if(key==='original')return shape().r;
 if(key==='free')return 0;
 const [a,b]=key==='custom'?cfg.custom:key.split(':').map(Number);
 return a/b
}
function defaultRect(){
 if(!ready())return [0,0,1,1];
 if(cfg.rects[cfg.active]){
  const [x,y,w,h]=cfg.rects[cfg.active],r=targetAspect()/shape().r;
  if(!r)return [x,y,w,h];
  const a=Math.min(1,r,Math.sqrt(w*h*r)),b=a/r;
  return [clamp(x+(w-a)/2,0,1-a),clamp(y+(h-b)/2,0,1-b),a,b]
 }
 const m=targetAspect()/shape().r||1,w=Math.min(m,1),h=Math.min(1/m,1);
 return [(1-w)/2,(1-h)/2,w,h]
}
function persistRecipe(ids=[id]){
 if(!ready())return saveChain;
 const data={ids,layout:JSON.parse(JSON.stringify(cfg))};
 for(const a of state.items)if(ids.includes(a.id))a.layout=data.layout;
 saveChain=saveChain.catch(()=>{}).then(()=>api('update',data));
 return saveChain
}
function fitMode(){return cfg.active==='free'?'crop':(cfg.fits[cfg.active]||cfg.fit)}
async function fetchFrame(){
 if(!ready())return;
 const rev=++frameVersion,key=id;
 await saveChain;
 if(rev!==frameVersion||key!==id)return;
 const out=await api('frame',{id,layout:cfg});
 if(rev!==frameVersion||key!==id||cropDrag||!ready())return;
 rect=out.rect;
 $('risk').classList.toggle('warn',out.risk);
 $('risk').textContent=out.risk?'主体可能被裁切，预计保留 '+Math.round(100*out.coverage)+'%。可移动取景框或选择留边。':
   (fitMode()!=='crop'?'完整显示校正后的画面':current().meta.score?'未发现明显主体裁切':'未检测到汽车，使用几何中心');
 if(cfg.angle)$('risk').textContent+=' 旋转校正会自动裁去边缘。';
 layout()
}
function paintControls(){
 all('[data-ratio]').forEach(b=>b.classList.toggle('on',cfg.active===b.dataset.ratio));
 all('[data-fit]').forEach(b=>{b.classList.toggle('on',fitMode()===b.dataset.fit);b.disabled=cfg.active==='free'});
 $('customSize').hidden=cfg.active!=='custom';[$('cw').value,$('ch').value]=cfg.custom;
 $('tilt').value=cfg.angle;$('deg').value=cfg.angle.toFixed(1);
 for(let k of ['flipX','flipY'])$(k).classList.toggle('on',cfg[k]);
 $('syncCrop').disabled=state.items.length<2;
 $('swap').disabled=cfg.active==='free'||cfg.active==='1:1';
 $('smart').disabled=cfg.active==='free';
 $('grid').hidden=!$('gridOn').checked
}
function changed(){
 if(!ready())return;
 rect=defaultRect();paintControls();layout();persistRecipe();fetchFrame()
}
function chooseRatio(k){
 cfg.active=k;zoom=1;px=py=0;changed()
}
function frameLayout(){
 if(!ready())return;
 const {w,h,k,r}=shape(),item=current(),v=$('viewport'),f=$('frame'),pad=fitMode()!=='crop',editing=mode==='crop'&&!pad;
 const [l,t,rw,rh]=editing||pad?[0,0,1,1]:rect;
 const ar=pad?targetAspect():r*rw/rh;
 let width=Math.min(v.clientWidth-18,(v.clientHeight-18)*ar)*zoom,height=width/ar;
 const ax=Math.max(0,(width-v.clientWidth)/2),ay=Math.max(0,(height-v.clientHeight)/2);
 px=clamp(px,-ax,ax);py=clamp(py,-ay,ay);
 Object.assign(f.style,{width:width+'px',height:height+'px',left:((v.clientWidth-width)/2+px)+'px',top:((v.clientHeight-height)/2+py)+'px'});
 const planeW=pad?Math.min(width,height*r):width,planeH=pad?planeW/r:height;
 const dx=(width-planeW)/2,dy=(height-planeH)/2;
 const scale=planeW/(w*k*rw),sw=item.w*scale,sh=item.h*scale;
 sourceLong=Math.max(sw,sh);
 const cx=planeW*(.5-l)/rw,cy=planeH*(.5-t)/rh;
 const transform=new DOMMatrix().rotate(cfg.angle).scale(cfg.flipX?-1:1,cfg.flipY?-1:1).rotate(cfg.turn*90);
 inverse=new DOMMatrix().translate(dx+cx,dy+cy).multiply(transform).scale(sw,sh).translate(-.5,-.5).inverse();
 for(const wrap of all('#frame .plane')){
   Object.assign(wrap.style,{left:dx+'px',top:dy+'px',width:planeW+'px',height:planeH+'px'});
   Object.assign(wrap.firstElementChild.style,{width:sw+'px',height:sh+'px',left:(cx-sw/2)+'px',top:(cy-sh/2)+'px',transform:transform.toString()})
 }
 for(const k of ['After','Before']){
   let img=$('bg'+k);img.hidden=fitMode()!=='blur';if(img.hidden)continue;
   const src=$(k==='After'?'result':'base').src;if(src&&img.src!==src)img.src=src;
   const mul=1.1*Math.max(width/planeW,height/planeH);
   Object.assign(img.style,{width:sw*mul+'px',height:sh*mul+'px',left:(width-sw*mul)/2+'px',top:(height-sh*mul)/2+'px',transform:transform.toString()})
 }
 const [x,y,a,b]=rect;
 $('box').hidden=!editing;
 Object.assign($('box').style,{left:x*100+'%',top:y*100+'%',width:a*100+'%',height:b*100+'%'});
 let W=Math.max(1,Math.round(w*k*a)),H=Math.max(1,Math.round(h*k*b));
 const target=targetAspect();
 if(target>=1)H=Math.max(1,Math.round(W/target));
 else if(target)W=Math.max(1,Math.round(H*target));
 if(pad){const longest=Math.round(Math.max(w,h)*k);W=Math.round(longest*Math.min(1,ar));H=Math.round(longest*Math.min(1,1/ar))}
 $('cropInfo').textContent=titleOf(cfg.active)+'　'+W+' × '+H+' px';
 $('ratio').textContent=zoom+'×';$('fit').classList.toggle('on',zoom===1);$('scope').classList.toggle('on',cfg.active==='2.39:1');
 $('zoom').disabled=mode==='crop';
}
function sourcePoint(u,v){
 let box=$('frame').getBoundingClientRect();
 const pt=new DOMPoint(u*box.width,v*box.height).matrixTransform(inverse);return [pt.x,pt.y]
}
for(const k of ['result','base'])$(k).addEventListener('load',layout);
for(const k of ratios){
 const b=btn(titleOf(k),()=>chooseRatio(k));b.dataset.ratio=k;$('ratios').append(b)
}
all('[data-fit]').forEach(b=>b.onclick=()=>{cfg.fits[cfg.active]=b.dataset.fit;changed()});
$('applySize').onclick=()=>{
 const a=+$('cw').value,b=+$('ch').value;
 if(a<.01||b<.01||a>10000||b>10000||a/b<.05||a/b>20)return toast('宽高比须在 1:20 至 20:1 之间');
 cfg.custom=[a,b];delete cfg.rects.custom;changed()
};
$('swap').onclick=()=>{
 const ratio=1/targetAspect();if(ratio<.05||ratio>20)return toast('此比例超出可互换范围');const key=ratios.find(k=>k.includes(':')&&Math.abs(k.split(':')[0]/k.split(':')[1]-ratio)<.000001);
 if(key)return chooseRatio(key);
 cfg.custom=cfg.active==='custom'?[cfg.custom[1],cfg.custom[0]]:[+ratio.toFixed(6),1];delete cfg.rects.custom;chooseRatio('custom')
};
$('gridOn').onchange=paintControls;
$('smart').onclick=()=>{cfg.fits[cfg.active]='crop';delete cfg.rects[cfg.active];changed()};
$('tilt').oninput=()=>{frameVersion++;cfg.angle=+$('tilt').value;$('deg').value=cfg.angle.toFixed(1);layout()};
$('tilt').onchange=changed;
$('deg').onchange=()=>{cfg.angle=+clamp(+$('deg').value,-45,45).toFixed(1);changed()};
$('straighten').onclick=()=>{cfg.angle=0;changed()};
for(const key of ['flipX','flipY'])$(key).onclick=()=>{
 cfg[key]=!cfg[key];cfg.angle=-cfg.angle;
 for(const box of Object.values(cfg.rects)){const i=key==='flipX'?0:1;box[i]=1-box[i]-box[i+2]}
 changed()
};
all('[data-turn]').forEach(b=>b.onclick=()=>{
 for(let n=(+b.dataset.turn+4)%4;n>0;n--){
  cfg.turn=(cfg.turn+1)%4;[cfg.flipX,cfg.flipY]=[cfg.flipY,cfg.flipX];
  for(const key in cfg.rects){
   let [x,y,w,h]=cfg.rects[key];cfg.rects[key]=[1-y-h,x,h,w]
  }
 }
 changed()
});
$('fit').onclick=()=>{zoom=1;px=py=0;layout()};
$('scope').onclick=()=>{if(ready())chooseRatio(cfg.active==='2.39:1'?'original':'2.39:1')};
$('zoom').onclick=()=>{zoom=zoom===1?2:zoom===2?3:1;layout()};
$('doneCrop').onclick=()=>setMode('edit');
$('restoreFrame').onclick=()=>{cfg=fresh();changed()};
$('syncCrop').onclick=()=>{
 const ids=selection.size>1?[...selection]:state.items.map(x=>x.id);
 confirmBox('同步构图','同步至 '+ids.length+' 张，覆盖已有构图。手动取景框按相对位置复制，智能构图将逐张计算。','同步',async()=>{await persistRecipe(ids);toast('已同步构图')})
};
for(const dir of ['nw','n','ne','e','se','s','sw','w']){
 const el=document.createElement('i');el.dataset.dir=dir;
 const pos=(a,b)=>dir.includes(a)?'-3px':dir.includes(b)?'calc(100% - 17px)':'calc(50% - 10px)';
 Object.assign(el.style,{cursor:dir+'-resize',left:pos('w','e'),top:pos('n','s')});$('box').append(el)
}
$('box').onpointerdown=e=>{
 e.preventDefault();e.stopPropagation();$('box').setPointerCapture(e.pointerId);frameVersion++;
 cropDrag={start:[e.clientX,e.clientY],original:rect.slice(),dir:e.target.dataset.dir||'',bounds:$('frame').getBoundingClientRect()}
};
$('box').onpointermove=e=>{
 if(!cropDrag)return;
 const {start,original,dir,bounds}=cropDrag,[x,y,w,h]=original;
 const u=(e.clientX-start[0])/bounds.width,v=(e.clientY-start[1])/bounds.height;
 if(!dir)rect=[clamp(x+u,0,1-w),clamp(y+v,0,1-h),w,h];
 else{
  const sx=dir.includes('w')?-1:dir.includes('e')?1:0,sy=dir.includes('n')?-1:dir.includes('s')?1:0;
  const ax=x+w*(1-sx)/2,ay=y+h*(1-sy)/2;
  const bound=(s,c)=>s===1?1-c:s===-1?c:2*Math.min(c,1-c);
  const maxW=bound(sx,ax),maxH=bound(sy,ay);
  let a=Math.min(maxW,Math.max(.025,w+sx*u)),b=Math.min(maxH,Math.max(.025,h+sy*v));
  if(cfg.active!=='free'){
    const factor=sx&&(!sy||Math.abs(u/w)>Math.abs(v/h))?1+sx*u/w:1+sy*v/h;
    const k=Math.min(maxW/w,maxH/h,Math.max(factor,.035/Math.max(w,h)));
    a=w*k;b=h*k
  }
  rect=[ax-a*(1-sx)/2,ay-b*(1-sy)/2,a,b]
 }
 layout()
};
$('box').onpointerup=()=>{if(!cropDrag)return;cropDrag=null;cfg.rects[cfg.active]=rect.slice();changed()};
$('box').onpointercancel=()=>{cropDrag=null;fetchFrame()};
function exportChoices(view,ids){
 const choices=label(view,'','div');choices.id='exportRatios';
 for(let k of ['current','full',...ratios.filter(k=>k!=='free')]){
   const l=label(choices,'','label'),cb=document.createElement('input');
   cb.type='checkbox';cb.value=k;cb.checked=k==='current';cb.id=k==='2.39:1'?'wide':'out-'+k;
   l.append(cb,k==='current'?'当前构图':k==='full'?'完整画面':k==='custom'?'自定义 '+cfg.custom.join(':'):titleOf(k))
 }
 const count=label(view,'','strong');count.id='exportCount';
 const chosen=()=>all('#exportRatios input:checked').map(i=>i.value);
 function update(){count.textContent=ids.length+' 张 × '+chosen().length+' 种构图，共 '+ids.length*chosen().length+' 张 JPG'}
 choices.onchange=update;update();
 label(view,'当前构图沿用每张的取景框。指定比例优先用该图已保存的构图，否则自动取景。完整画面仅保留旋转和翻转。');
 const row=label(view,'','label'),ps=document.createElement('input');ps.type='checkbox';ps.id='psd';row.append(ps,' 另存一份原始方向、未裁剪的 16 位 PSD 母版');
 label(view,'每张 3300 万像素 PSD 约占 1 GB。');
 return ()=>{const keys=chosen();if(!keys.length)count.textContent='请至少选择一种构图';return keys}
}

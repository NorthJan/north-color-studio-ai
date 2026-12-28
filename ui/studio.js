'use strict';
const $=id=>document.getElementById(id), all=sel=>Array.from(document.querySelectorAll(sel));
const svg={plus:'M5 12h14M12 5v14',layers:'m12 3 10 5-10 5L2 8Zm-10 9 10 5 10-5M2 16l10 5 10-5',export:'M12 16V3m-5 5 5-5 5 5M4 14v6h16v-6',eye:'M2 12Q12-3 22 12 12 27 2 12Zm13 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0',zoom:'M16 16l5 5M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0M6 10h8M10 6v8',trash:'M3 6h18M9 3h6M6 6l1 15h10l1-15M10 10v7m4-7v7',reset:'M4 10a8 8 0 1 1 2 8M4 4v6h6',play:'M6 3l14 9-14 9Z'};
all('i[data-i]').forEach(el=>el.innerHTML='<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75"><path d="'+svg[el.dataset.i]+'"/></svg>');
const icon=$('play').innerHTML;
const stages=['原片','基础影调','压暗环境','冷暖分色','局部提亮','电影质感'];
const partNames={car:'汽车主体',paint:'车漆参考区',wheel:'轮毂与轮胎',glass:'玻璃',light:'车灯'};
const swatches={ice:['#1f394c','#54b2da','#ecc08b'],gold:['#1a1b1b','#866642','#ffd190'],steel:['#344248','#78939e','#b8c2c7'],film:['#7f9793','#e6c9a8','#f6eadd'],track:['#172028','#464e57','#c94b39'],clean:['#9b9fa2','#dae0e2','#faf9f3'],night:['#2d206c','#aa5198','#56bdda'],neutral:['#535b62','#8d949a','#ced1d5']};
let state={items:[],jobs:[]},id=null,p={},strokes=[],selection=new Set(),mode='edit',stage=5,cut=47,scope=false,zoom=1,px=0,py=0,part='car',erase=false,drag=null,space=false,holding=false;
let playTimer,toastTimer,previewTimer,liveVersion=0,rendering=false,requested=false,maskVersion=0,libraryVersion='',polling=false,dialogType='',inputTimer,readyID='',saveChain=Promise.resolve();
const current=()=>state.items.find(x=>x.id===id), ready=()=>current()?.status==='ready';
function native(action,opts={}){if(!window.webkit?.messageHandlers?.studio){toast('请在 North 桌面应用中使用此功能');return}window.webkit.messageHandlers.studio.postMessage({action,...opts})}
function toast(msg){clearTimeout(toastTimer);$('toast').textContent=msg;$('toast').hidden=false;toastTimer=setTimeout(()=>$('toast').hidden=true,3500)}
async function api(op,obj={},binary=false){
 const r=await fetch('api',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({op,...obj})});
 if(!r.ok)throw Error((await r.json()).error);return binary?r.blob():r.json()
}
window.onunhandledrejection=e=>toast(e.reason.message);
function btn(text,fn,cl=''){const b=document.createElement('button');b.textContent=text;b.onclick=fn;b.className=cl;return b}
function replaceImg(el,blob){const old=el.src;el.src=URL.createObjectURL(blob);if(old.startsWith('blob:'))URL.revokeObjectURL(old)}
function label(parent,txt,tag='p'){let a=document.createElement(tag);a.textContent=txt;parent.append(a);return a}
function dialog(title,type=''){
 dialogType=type;$('heading').textContent=title;$('content').replaceChildren();$('actions').replaceChildren();if(!$('modal').open)$('modal').showModal();return $('content')
}
function closeDialog(){$('modal').close();dialogType=''}
$('close').onclick=closeDialog;$('modal').onclose=()=>{if(!$('modal').open)dialogType=''};
function confirmBox(title,txt,action,fn){let root=dialog(title);label(root,txt);$('actions').append(btn('取消',closeDialog),btn(action,()=>{closeDialog();fn()},'primary'))}
function persist(stroke=false,ids=[id]){
 if(!ready())return saveChain;
 const data=JSON.parse(JSON.stringify(stroke?{ids,strokes}:{ids,p}));
 for(let item of state.items)if(ids.includes(item.id)&&!stroke)item.p={...p};
 saveChain=saveChain.catch(()=>{}).then(()=>api('update',data));return saveChain
}
function histogram(){
 const c=$('hist'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);
 if(!ready())return;
 const hist=current().meta.hist;
 const high=Math.max(...hist.flatMap(a=>a.slice(3,-3)),1);
 ctx.globalCompositeOperation='screen';
 hist.forEach((a,i)=>{ctx.fillStyle=['#e06d6a99','#65cca288','#599dfaaf'][i];ctx.beginPath();ctx.moveTo(0,c.height);a.forEach((v,j)=>ctx.lineTo(c.width*j/95,c.height*(1-Math.min(1,Math.sqrt(v/high)*.94))));ctx.lineTo(c.width,c.height);ctx.fill()})
}
function filmstrip(){
 const sig=state.items.map(x=>x.id+x.status).join('|');
 if(sig!==libraryVersion){
  libraryVersion=sig;
  let retain=new Map(all('.slide').map(b=>[b.dataset.token,b]));
  let roll=$('roll'),offset=roll.scrollLeft;
  const list=state.items.map((x,n)=>{
    const key=x.id+x.status;
    let b=retain.get(key);
    if(b){b.querySelector('small').textContent=String(n+1).padStart(2,'0');return b}
    b=btn('',e=>switchPhoto(x.id,e),'slide');b.dataset.id=x.id;b.dataset.token=key;b.title=x.name;
    if(x.status==='ready'){
      let im=new Image();im.draggable=false;b.append(im);api('thumb',{id:x.id},true).then(blob=>{if(b.isConnected)replaceImg(im,blob)})
    } else label(b,{queued:'等待',analyzing:'识别中',error:'失败'}[x.status],'span');
    label(b,String(n+1).padStart(2,'0'),'small');label(b,'','b');return b
  });
  for(const v of retain.values())if(!list.includes(v)&&v.querySelector('img'))URL.revokeObjectURL(v.querySelector('img').src);
  roll.replaceChildren(...list);roll.scrollLeft=offset;
 }
 const every=state.items.length>0&&selection.size===state.items.length;
 $('select').textContent=every&&selection.size>1?'取消全选':'全选';
 $('count').textContent='已选 '+selection.size+' / '+state.items.length+' 张';
 $('sync').disabled=!ready()||state.items.length<2;
 $('remove').disabled=!selection.size;
 $('export').disabled=!state.items.some(x=>selection.has(x.id)&&x.status!=='error');
 all('.slide').forEach((b,n)=>{
   let x=state.items[n],active=selection.has(x.id);
   b.classList.toggle('focus',x.id===id);b.classList.toggle('selected',active);
   let mark=b.querySelector('b'),warn=!!(x.error||x.meta?.warning);
   mark.hidden=!active&&!warn;mark.textContent=warn?'!':'✓';mark.classList.toggle('warn',warn)
 });
}
async function refresh(force=false){
 if(polling&&!force)return;
 polling=true;
 try{
   const old=current()?.status,oldPresets=JSON.stringify(state.presets);
   state=await api('state');if(oldPresets!==JSON.stringify(state.presets))presetList();
   if(!current()&&state.items.length){id=state.items[0].id;selection=new Set([id])}
   if(!state.items.length){id=null;selection.clear()}
   if(old!==current()?.status||readyID!==id||force)await loadPhoto();
   filmstrip();updateQueue()
 }finally{polling=false}
}
async function switchPhoto(key,e={}){
 if(e.shiftKey&&id){let a=state.items.findIndex(x=>x.id===id),b=state.items.findIndex(x=>x.id===key);selection=new Set(state.items.slice(Math.min(a,b),Math.max(a,b)+1).map(x=>x.id))}
 else if(e.metaKey||e.ctrlKey){if(selection.has(key)&&selection.size>1){selection.delete(key);key=selection.has(id)?id:[...selection][0]}else selection.add(key)}
 else selection=new Set([key]);
 if(key!==id){await saveChain;id=key;await loadPhoto()}
 filmstrip();document.querySelector('.slide.focus')?.scrollIntoView({block:'nearest',inline:'nearest'})
}
async function loadPhoto(){
 stopPlay();const a=current();readyID=id;stage=5;zoom=1;px=py=0;strokes=[];liveVersion++;
 $('blank').hidden=!!a;$('frame').hidden=true;$('wait').hidden=!a||a.status==='error';$('wait').textContent='正在分析照片…';
 $('error').hidden=a?.status!=='error';$('file').textContent=a?.name||'照片库';$('dims').textContent='';$('aiScore').textContent='';
 $('scroll').inert=!ready();$('scroll').style.opacity=ready()?1:.45;histogram();
 if(!a)return;
 if(a.status==='error'){$('error').textContent='无法打开这张照片，请检查文件和读取权限。';$('error').append(btn('重新分析',async()=>{await api('retry',{ids:[id]});refresh(true)}));return}
 if(!ready())return;
 p={...a.p};$('dims').textContent=a.w+' × '+a.h;
 $('aiScore').textContent=a.meta.score?'车辆 '+a.meta.score+'%'+(a.meta.refined?' · 精细轮廓':''):'未识别车辆';
 $('hint').textContent=a.meta.warning||'自动识别结果可手动修正。玻璃与车漆区域可能包含反光或相邻部件。';
 $('meter').textContent='自动补偿  '+(a.meta.ev>0?'+':'')+a.meta.ev+' EV　色温偏移 '+a.meta.wb;
 const [base,lines]=await Promise.all([api('base',{id},true),api('strokes',{id})]);if(a.id!==id)return;
 strokes=lines;replaceImg($('base'),base);replaceImg($('result'),base);$('frame').hidden=false;
 controls();layout();setMode(mode);requestPreview()
}
function layout(){
 if(!ready())return;
 const v=$('viewport'),box=$('frame'),ratio=current().w/current().h;
 let crop=scope?Math.max(ratio,2.39):ratio;
 let w=Math.min(v.clientWidth-12,(v.clientHeight-10)*crop)*zoom,h=w/ratio,vis=w/crop;
 const a=Math.max(0,(w-v.clientWidth)/2),b=Math.max(0,(vis-v.clientHeight)/2);
 px=Math.min(a,Math.max(-a,px));py=Math.min(b,Math.max(-b,py));
 Object.assign(box.style,{width:w+'px',height:h+'px',left:((v.clientWidth-w)/2+px)+'px',top:((v.clientHeight-h)/2+py)+'px',clipPath:'inset('+Math.max(0,(h-vis)/2)+'px 0)'});
 for(const k of ['left','right'])$(k).style.top=(12+(h-vis)/2)+'px';
 $('ratio').textContent=zoom+'×';$('fit').classList.toggle('on',!scope&&zoom===1);$('scope').classList.toggle('on',scope)
}
new ResizeObserver(layout).observe($('viewport'));
function split(){
 let compare=mode==='compare'&&!holding&&stage>0;
 $('frame').style.setProperty('--cut',(holding?100:compare?cut:0)+'%');
 $('separator').hidden=!compare;$('left').hidden=!compare||cut<14;$('right').hidden=!compare||cut>86;
 $('right').textContent=stages[stage];$('overlay').hidden=mode!=='mask'||holding;
 $('frame').style.cursor=space?'grab':mode==='mask'?'crosshair':compare?'ew-resize':zoom>1?'grab':'default'
}
function setMode(m){
 mode=m;all('[data-mode]').forEach(b=>b.classList.toggle('on',b.dataset.mode===m));
 $('adjust').hidden=m==='mask';$('maskPanel').hidden=m!=='mask';split();if(m==='mask'&&ready())loadMask()
}
function requestPreview(delay=0,fast=false){
 if(!ready())return;
 const version=++liveVersion;
 clearTimeout(previewTimer);previewTimer=setTimeout(async()=>{
   if(rendering){requested=true;return}
   rendering=true;requested=false;
   $('wait').textContent='正在渲染…';$('wait').hidden=false;
   try{let blob=await api('preview',{id,p,stage,strokes,fast},true);if(version===liveVersion&&ready()){replaceImg($('result'),blob);$('wait').hidden=true}}
   catch(e){$('wait').hidden=true;toast(e.message)}
   finally{rendering=false;if(requested&&ready())requestPreview()}
 },delay);
 showStage()
}
function showStage(){all('.stage').forEach((b,k)=>b.classList.toggle('active',k===stage));split()}
function stopPlay(){clearInterval(playTimer);playTimer=null;$('play').innerHTML=icon}
function selectStage(n){stage=n;requestPreview()}
$('play').onclick=()=>{if(playTimer){stopPlay();return}if(!ready())return;setMode('edit');$('play').textContent='Ⅱ';selectStage(0);playTimer=setInterval(()=>{if(stage===5)stopPlay();else selectStage(stage+1)},1700)};
stages.forEach((n,k)=>{let b=btn('',()=>{stopPlay();selectStage(k)},'stage');label(b,'0'+k,'em');label(b,n,'span');$('stages').append(b)});
all('[data-mode]').forEach(b=>b.onclick=()=>{if(b.dataset.mode==='compare'&&!stage)selectStage(5);setMode(b.dataset.mode)});
$('orig').onpointerdown=e=>{e.target.setPointerCapture(e.pointerId);holding=true;split()};
window.addEventListener('pointerup',()=>{holding=false;split()});
$('fit').onclick=()=>{scope=false;zoom=1;layout()};$('scope').onclick=()=>{scope=!scope;zoom=1;layout()};$('zoom').onclick=()=>{zoom=zoom===1?2:zoom===2?3:1;layout()};
function change(){stopPlay();stage=5;controls();persist();requestPreview()}
const fields={local:[['bodyEV','车漆 EV',-2,2,.05],['wheelEV','轮毂 EV',-2,2,.05],['glassEV','玻璃 EV',-2,2,.05],['lightEV','车灯 EV',-2,2,.05]],strength:[['amount','风格强度']],basic:[['exposure','曝光',-2,2,.05],['temperature','色温',-100],['contrast','对比度',-100],['saturation','饱和度',-100],['split','冷暖分色',-100]],detail:[['backdrop','环境压暗'],['lift','局部提亮'],['texture','细节增强'],['protect','车漆保护'],['vignette','暗角'],['grain','颗粒']]};
for(let section in fields)for(let [key,name,min=0,max=100,step=1] of fields[section]){
 let row=label($(section),name,'label');row.className='param';let r=document.createElement('input');
 Object.assign(r,{type:'range',min,max,step,id:key});row.append(r);label(row,'','span');
 r.oninput=()=>{p[key]=+r.value;stopPlay();stage=5;slider(r);requestPreview(45,true)};
 r.onchange=change;r.ondblclick=()=>{p[key]=state.styles[p.style].p[key];change()}
}
function slider(r){const k=(r.value-r.min)/(r.max-r.min)*100;r.style.background='linear-gradient(to right,#89baaF '+k+'%, #465159 '+k+'%)';r.nextElementSibling.textContent=(r.id==='exposure'||r.id.endsWith('EV'))?Number(r.value).toFixed(2):r.value}
function controls(){
 $('auto').checked=p.auto;$('meter').hidden=!p.auto;
 all('.param input').forEach(r=>{r.value=p[r.id];slider(r)});
 all('#styles button').forEach(b=>b.classList.toggle('on',p.style===b.dataset.style))
}
function presetList(){
 $('styles').replaceChildren();for(const [key,v] of Object.entries(state.styles)){
 const b=btn('',()=>{p={...v.p};$('custom').value='';change()});b.dataset.style=key;
 const [a,m,z]=swatches[key];let sw=label(b,'','b');sw.style.background='linear-gradient(120deg,'+a+' 36%,'+m+' 37% 70%,'+z+' 71%)';label(b,v.name,'span');$('styles').append(b)}
 $('mine').hidden=!Object.keys(state.presets).length;$('custom').replaceChildren(new Option('我的预设',''));for(const name of Object.keys(state.presets))$('custom').add(new Option(name,name));if(ready())controls()
}
$('custom').onchange=()=>{if($('custom').value){p={...state.presets[$('custom').value]};change()}};
$('auto').onchange=()=>{p.auto=$('auto').checked;change()};
$('reset').onclick=()=>{if(ready()){p={...state.styles[p.style].p};change()}};
$('save').onclick=()=>{let el=dialog('保存当前参数');let input=document.createElement('input');input.type='text';input.placeholder='输入预设名称';input.maxLength=32;el.append(input);input.focus();
 $('actions').append(btn('保存',async()=>{let name=input.value.trim();if(!name)return;await api('save',{name,p});closeDialog();await refresh();$('custom').value=name;toast('已保存预设')},'primary'))};
$('del').onclick=()=>{let name=$('custom').value;if(name)confirmBox('删除预设',name,'删除',async()=>{await api('delete',{name});refresh()})};
async function loadMask(){
 if(!ready()||mode!=='mask')return;
 const version=++maskVersion,c=$('overlay'),ctx=c.getContext('2d');
 const blob=await api('mask',{id,key:part,strokes},true);
 const im=new Image();replaceImg(im,blob);await im.decode();URL.revokeObjectURL(im.src);
 if(version!==maskVersion||!ready())return;
 c.width=im.naturalWidth;c.height=im.naturalHeight;ctx.drawImage(im,0,0);
 const data=ctx.getImageData(0,0,c.width,c.height);
 let pixels=0;for(let i=0;i<data.data.length;i+=4){let a=data.data[i];if(a>100)pixels++;data.data.set([255,129,40,a*.61],i)}
 ctx.putImageData(data,0,0);
 $('hint').textContent=(pixels?('覆盖画面 '+(100*pixels/(c.width*c.height)).toFixed(1)+'%　'):'未找到此区域。')+(current().meta.warning||'请检查反光与边缘，可用画笔修正。');
 $('undo').disabled=!strokes.length;all('#parts button').forEach(b=>b.classList.toggle('on',part===b.dataset.part))
}
for(let key in partNames){let b=btn('',()=>{part=key;loadMask()});label(b,'','span');b.append(partNames[key]);b.dataset.part=key;$('parts').append(b)}
$('paint').onclick=()=>{erase=false;$('paint').classList.add('on');$('erase').classList.remove('on')};
$('erase').onclick=()=>{erase=true;$('paint').classList.remove('on');$('erase').classList.add('on')};
$('size').oninput=()=>$('sizeVal').textContent=$('size').value;
function maskChanged(){persist(true);loadMask();requestPreview()}
$('undo').onclick=()=>{strokes.pop();maskChanged()};
$('resetMask').onclick=()=>{strokes=strokes.filter(s=>s.key!==part);maskChanged()};
function pointer(e){
 const r=$('frame').getBoundingClientRect(),x=Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),y=Math.min(1,Math.max(0,(e.clientY-r.top)/r.height));
 if(drag.pan){px=drag.px+e.clientX-drag.x;py=drag.py+e.clientY-drag.y;layout();return}
 if(mode==='compare'){cut=x*100;split();return}
 if(!drag.line)return;
 const c=$('overlay'),ctx=c.getContext('2d'),pts=drag.line.points,last=pts.at(-1)||[x,y];
 pts.push([+x.toFixed(5),+y.toFixed(5)]);
 ctx.save();ctx.globalCompositeOperation=erase?'destination-out':'source-over';ctx.strokeStyle=erase?'black':'rgba(255,129,40,.7)';
 ctx.lineWidth=drag.line.width*Math.max(c.width,c.height);ctx.lineCap='round';ctx.beginPath();ctx.moveTo(last[0]*c.width,last[1]*c.height);ctx.lineTo(x*c.width+.01,y*c.height+.01);ctx.stroke();ctx.restore()
}
$('frame').onpointerdown=e=>{
 if(!ready()||holding)return;
 e.preventDefault();$('frame').setPointerCapture(e.pointerId);
 drag={pan:space||mode==='edit',x:e.clientX,y:e.clientY,px,py};
 if(!drag.pan&&mode==='mask'){const r=$('frame').getBoundingClientRect();drag.line={key:part,width:+$('size').value/Math.max(r.width,r.height),erase,points:[]}}
 pointer(e)
};
$('frame').onpointermove=e=>{if(drag)pointer(e)};
$('frame').onpointerup=()=>{if(drag?.line){strokes.push(drag.line);maskChanged()}drag=null};
$('frame').onpointercancel=()=>{drag=null;holding=false;split();loadMask()};
window.onkeydown=e=>{
 if($('modal').open||e.target.tagName==='SELECT')return;
 if(e.code==='Space'){space=true;split();e.preventDefault()}
 if(e.metaKey&&e.key.toLowerCase()==='z'&&mode==='mask'&&strokes.length){$('undo').click();e.preventDefault()}
 if(e.target.tagName==='INPUT')return;
 if(['ArrowLeft','ArrowRight'].includes(e.key)){
  const n=state.items.findIndex(x=>x.id===id)+(e.key==='ArrowRight'?1:-1);
  if(state.items[n])switchPhoto(state.items[n].id,e)
 }
};
window.onkeyup=e=>{if(e.code==='Space'){space=false;split()}};
window.onblur=()=>{space=false;holding=false;split()};
$('add').onclick=$('choose').onclick=()=>native('add');
window.northDrop=paths=>window.northPick('add',paths);
window.northPick=async(action,paths)=>{
 if(action==='out'){await api('out',{path:paths[0]});state.out=paths[0];if($('outPath'))$('outPath').textContent=state.out;return}
 let data=await api('add',{paths});if(!data.ids.length)return toast('没有新增照片，请检查格式或是否已导入');
 await saveChain;id=data.ids[0];selection=new Set(data.ids);await refresh(true);toast('已加入 '+data.ids.length+' 张照片')
};
$('select').onclick=()=>{selection=new Set(selection.size===state.items.length&&id?[id]:state.items.map(x=>x.id));filmstrip()};
$('sync').onclick=()=>{let ids=selection.size>1?[...selection]:state.items.map(x=>x.id);confirmBox('同步调色参数','将当前风格与参数应用到 '+ids.length+' 张照片。保留各自的 AI 蒙版和测光结果。','同步',async()=>{await persist(false,ids);toast('已同步 '+ids.length+' 张')})};
$('remove').onclick=()=>confirmBox('从照片库中移除','将移除选中照片的编辑记录，磁盘上的原片和成片均保留。','移除',async()=>{await saveChain;await api('remove',{ids:[...selection]});selection.clear();id=null;libraryVersion='!';await refresh(true)});
function jobsActive(){return state.jobs.filter(j=>['waiting','running'].includes(j.status))}
let oldBusy;
function updateQueue(){
 const active=jobsActive().length;
 $('qCount').textContent=active||state.jobs.length;
 if(oldBusy!==!!active){oldBusy=!!active;window.webkit?.messageHandlers?.studio?.postMessage({action:'busy',busy:oldBusy})}
 if(dialogType!=='queue')return;
 const view=$('content'),offset=view.scrollTop;view.replaceChildren();
 const done=state.jobs.filter(j=>j.status==='done').length;
 $('heading').textContent='导出任务　'+done+' / '+state.jobs.length;
 if(!state.jobs.length)label(view,'暂时没有导出记录。');
 for(const j of [...state.jobs].sort((a,b)=>['running','error','waiting','done','cancelled'].indexOf(a.status)-['running','error','waiting','done','cancelled'].indexOf(b.status))){
   const row=document.createElement('div');row.className='job '+j.status;
   if(j.status==='done')row.append(btn('打开文件夹',()=>native('show',{path:j.dest})));
   if(j.status==='error'&&state.items.some(x=>x.id===j.id))row.append(btn('重试',async()=>{await api('export',{ids:[j.id],wide:j.wide,psd:j.psd});refresh()}));
   label(row,j.name,'strong');label(row,j.detail,'small');view.append(row)
 }
 view.scrollTop=offset;$('actions').replaceChildren();
 if(active)$('actions').append(btn('取消排队',async()=>{await api('cancel');refresh()}),btn(state.paused?'继续导出':'完成当前后暂停',async()=>{await api('pause',{on:!state.paused});refresh()}));
 $('actions').append(btn('清理记录',async()=>{await api('clear');refresh()}))
}
$('queue').onclick=()=>{dialog('导出任务','queue');updateQueue()};
$('export').onclick=()=>{
 const ids=state.items.filter(x=>selection.has(x.id)&&x.status!=='error').map(x=>x.id);
 const view=dialog('导出 '+ids.length+' 张照片','export');
 label(view,'原尺寸 JPG · sRGB · 含参数文件，未识别完的照片会排队等待','strong');
 if(ids.length!==selection.size)label(view,'排除读取失败的照片，将导出 '+ids.length+' 张。');
 for(let [key,name] of [['wide','另存 2.39:1 居中宽银幕 JPG'],['psd','另存 Photoshop 16 位分层 PSD']]){
   let row=label(view,'','label');let cb=document.createElement('input');cb.type='checkbox';cb.id=key;row.append(cb,' '+name)
 }
 label(view,'每张 3300 万像素 PSD 约占 1 GB。处理时请保持 Photoshop 可用，等待当前文件保存完成。');
 label(view,'导出位置','strong');
 const path=btn(state.out,()=>native('out'),'path');path.id='outPath';view.append(path);
 $('actions').append(btn('更改文件夹',()=>native('out')),btn('开始导出',async e=>{
   e.currentTarget.disabled=true;await saveChain;
   try{await api('export',{ids,psd:$('psd').checked,wide:$('wide').checked});native('busy',{busy:true});await refresh(true);$('queue').click()}catch(err){closeDialog();toast(err.message)}
 },'primary'))
};
refresh(true).then(()=>setInterval(()=>{if(state.items.some(x=>['queued','analyzing'].includes(x.status))||jobsActive().length||dialogType==='queue')refresh()},1000));

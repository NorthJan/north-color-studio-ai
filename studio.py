#!/usr/bin/env python3
from pathlib import Path
import json,os,hashlib,threading,queue,secrets,subprocess,tempfile,traceback,time,shutil
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from datetime import datetime
from core.layout import Plan, options, targets
from core.grade import PRESETS,defaults,settings,render,writejpg,photoshop,masks_for,rgb8
from core.vision import analyze,decode,FORMATS,KEYS
from PIL import Image
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parent
HOME=Path(os.getenv('NORTH_DATA',Path.home()/'Library/Application Support/North Color Studio AI'))
HOME.mkdir(parents=True,exist_ok=True)
CACHE=HOME/'cache';CACHE.mkdir(exist_ok=True)
STATE=HOME/'library.json'
TOKEN=secrets.token_hex(22)
lock=threading.RLock()
todo=queue.Queue()
batch=queue.Queue()
processing=threading.Semaphore(1)
paused=threading.Event()
library={'items':{},'presets':{},'out':str(Path.home()/'Pictures/North Color Studio AI')}
jobs=[]
def load():
    if STATE.exists():
        library.update(json.loads(STATE.read_text()))
    for folder in CACHE.iterdir():
        if folder.is_dir() and not folder.is_symlink() and len(folder.name)==24 and folder.name not in library['items']:
            shutil.rmtree(folder,ignore_errors=True)
    for item in library['items'].values():
        item['p']=settings(item['p'])
        if not Path(item['path']).exists():
            item.update(status='error',error='找不到原片，或没有访问权限')
            continue
        if item['status']!='ready' or not (CACHE/item['id']/'car.png').exists():
            item['status']='queued';todo.put(item['id'])
    if not STATE.exists() and os.getenv('NORTH_TEST_IMAGE'):
        add([Path(os.environ['NORTH_TEST_IMAGE'])])
def save():
    with lock:
        tmp=STATE.with_suffix('.new')
        tmp.write_text(json.dumps(library,ensure_ascii=False))
        tmp.replace(STATE)
def add(paths):
    new=[]
    with lock:
        for path in paths:
            path=Path(path).expanduser().resolve()
            files=sorted(path.iterdir()) if path.is_dir() else [path]
            for f in files:
                if not f.is_file() or f.suffix.lower() not in FORMATS or f.name.startswith('.'):continue
                stat=f.stat()
                key=hashlib.sha256(f'{f}|{stat.st_size}|{stat.st_mtime_ns}'.encode()).hexdigest()[:24]
                if key in library['items']:continue
                library['items'][key]=dict(id=key,name=f.name,path=str(f),status='queued',stamp=stat.st_mtime_ns,p=defaults('ice'),strokes=[])
                new.append(key);todo.put(key)
        save()
    return new
def analysis_worker():
    while True:
        key=todo.get()
        try:
            with lock:
                item=library['items'].get(key)
                if not item:continue
                item.update(status='analyzing',error='')
            folder=CACHE/key;folder.mkdir(exist_ok=True)
            a,(w,h)=decode(Path(item['path']),1600)
            rgb=(a>>8).astype(np.uint8)
            Image.fromarray(rgb).save(folder/'base.jpg',quality=96,subsampling=0)
            cv.imwrite(str(folder/'base.png'),cv.cvtColor(rgb,cv.COLOR_RGB2BGR))
            thumb=Image.fromarray(rgb);thumb.thumbnail((300,210));thumb.save(folder/'thumb.jpg',quality=88)
            info=analyze(rgb,folder)
            with lock:item.update(status='ready',w=w,h=h,meta=info)
        except Exception as e:
            with lock:item.update(status='error',error=str(e) or '解码失败')
            traceback.print_exc()
        finally:
            save();todo.task_done()
def write_export(job):
    item=job['item'];key=item['id'];folder=CACHE/key
    def progress(msg):job['detail']=msg
    path=Path(item['path'])
    if path.stat().st_mtime_ns!=item['stamp']:raise ValueError('源文件已变化，请重新导入')
    dest=Path(job['dest']);dest.mkdir(parents=True,exist_ok=True)
    needed=item['w']*item['h']*(93 if job['psd'] else 7)
    if shutil.disk_usage(dest).free<needed+1024**3:raise ValueError('导出磁盘空间不足')
    progress('解码原片')
    a,(w,h)=decode(path)
    if (w,h)!=(item['w'],item['h']):raise ValueError('解码尺寸不符，请重新导入')
    with tempfile.TemporaryDirectory(dir=dest,prefix='.processing-') as tmp:
        tmp=Path(tmp)
        x=render(a,folder,item['meta'],item['p'],item['strokes'],work=tmp if job['psd'] else None,progress=progress)
        progress('保存 JPG')
        name=job['stem']
        def commit(source,suffix,sub=''):
            parent=dest/sub
            parent.mkdir(exist_ok=True)
            target=parent/(name+suffix)
            # Exclusive creation preserves originals on external drives without hard links.
            try:os.link(source,target)
            except FileExistsError:raise
            except OSError:
                with source.open('rb') as fi,target.open('xb') as fo:shutil.copyfileobj(fi,fo,1024*1024)
            source.unlink()
        composition=Plan(item,folder,item.get('layout',{}))
        versions=[]
        for frame,view in composition.outputs(x,job['targets']):
            progress('正在导出 '+frame['label'])
            writejpg(tmp/'main.jpg',view,98)
            commit(tmp/'main.jpg','.jpg',frame['label'])
            versions.append(dict(frame,width=view.shape[1],height=view.shape[0]))
            del view
        job['risk']=any(v['risk'] for v in versions)
        if job['psd']:
            del x,a
            progress('Photoshop 正在合成 16 位 PSD')
            photoshop(tmp,tmp/'ready.psd')
            commit(tmp/'ready.psd','.psd')
        recipe=dict(layout=composition.cfg,outputs=versions,file=path.name,params=item['p'],strokes=item['strokes'],analysis={k:v for k,v in item['meta'].items() if k!='hist'})
        (tmp/'edit.json').write_text(json.dumps(recipe,ensure_ascii=False,indent=2))
        commit(tmp/'edit.json','.north.json')
def export_worker():
    while True:
        job=batch.get()
        try:
            while paused.is_set() and job['status']=='waiting':time.sleep(.3)
            if job['status']=='cancelled':continue
            while job['status']=='waiting':
                with lock:
                    item=library['items'].get(job['item']['id'])
                    if job['item']['status']=='ready':item=job['item']
                    if not item or item['status']=='error':raise RuntimeError('请重新导入或修复源文件后重试')
                    if item['status']=='ready' and not paused.is_set():
                        job['item']={**item,'p':job['item']['p'],'strokes':job['item']['strokes'],'layout':job['item'].get('layout',{})}
                        break
                    job['detail']='等待继续' if paused.is_set() else '等待 AI 识别'
                time.sleep(.25)
            if job['status']=='cancelled':continue
            job.update(status='running',detail='准备导出')
            write_export(job)
            job.update(status='done',detail='已完成 · 请检查主体裁切' if job.get('risk') else '已完成')
        except Exception as e:
            traceback.print_exc();job.update(status='error',detail=str(e)[:350])
        finally:batch.task_done()
def start(data):
    dest=Path(library['out'])/datetime.now().strftime('North_%Y%m%d_%H%M%S_%f')
    pending=[]
    for i,key in enumerate(data['ids']):
        item=library['items'][key]
        if item['status']=='error':continue
        snapshot=dict(item)
        if 'custom' in data and 'custom' in data.get('targets',[]):
            cfg=options(item.get('layout',{}))
            if cfg['custom']!=data['custom']:cfg['rects'].pop('custom',None)
            snapshot['layout']=options({**cfg,'custom':data['custom']})
        pending.append(dict(item=snapshot, name=item['name'],dest=str(dest),stem=f'{i+1:03}_{Path(item["name"]).stem[:100]}',status='waiting',detail='等待导出',targets=targets(data),custom=snapshot.get('layout',{}).get('custom',[5,4]),psd=bool(data.get('psd'))))
    if not pending:raise ValueError('所选照片尚未就绪')
    if not any(j['status'] in ('waiting','running') for j in jobs):paused.clear()
    for j in pending:jobs.append(j);batch.put(j)
    return {'count':len(pending),'dest':str(dest)}
def current():
    items=[{k:v for k,v in a.items() if k not in ('path','stamp','strokes')} for a in library['items'].values()]
    return dict(items=items,styles={k:{'name':v[0],'p':defaults(k)} for k,v in PRESETS.items()},presets=library['presets'],out=library['out'],paused=paused.is_set(),jobs=[{k:v for k,v in j.items() if k!='item'}|{'id':j['item']['id']} for j in jobs])
def image_reply(d):
    key=d['id']
    with lock:item=library['items'][key].copy()
    folder=CACHE/key
    if d['op']=='frame':
        cfg=options(d['layout'])
        return Plan(item,folder,cfg).frame(cfg['active'])
    if d['op']=='thumb':return (folder/'thumb.jpg').read_bytes()
    if d['op']=='base':return (folder/'base.jpg').read_bytes()
    with processing:
        rgb=cv.cvtColor(cv.imread(str(folder/'base.png')),cv.COLOR_BGR2RGB)
        strokes=d.get('strokes',item['strokes'])
        if d['op']=='mask':
            mask=masks_for(folder,strokes,rgb.shape[:2])[d['key']]
            return cv.imencode('.png',mask)[1].tobytes()
        if d.get('fast'):rgb=cv.resize(rgb,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
        x=render(rgb.astype('uint16')*257,folder,item['meta'],d['p'],strokes,int(d['stage']))
        return cv.imencode('.jpg',cv.cvtColor(rgb8(x),cv.COLOR_RGB2BGR),[cv.IMWRITE_JPEG_QUALITY,95])[1].tobytes()
def api(d):
    op=d['op']
    if op in ['preview','thumb','mask','base','frame']:return image_reply(d)
    with lock:
        items=library['items']
        if op=='state':return current()
        if op=='add':return {'ids':add(d['paths'])}
        if op=='export':return start(d)
        if op=='pause':paused.set() if d['on'] else paused.clear()
        if op=='cancel':
            for j in jobs:
                if j['status']=='waiting':j.update(status='cancelled',detail='已取消')
            paused.clear()
        if op=='clear':jobs[:]=[j for j in jobs if j['status'] in ['running','waiting']]
        if op=='out':library['out']=str(Path(d['path']).resolve())
        if op=='remove':
            for k in d['ids']:items.pop(k,None)
        if op=='strokes':return items[d['id']]['strokes']
        if op=='update':
            for k in d['ids']:
                if k in items:
                    if 'layout' in d:items[k]['layout']=options(d['layout'])
                    if 'p' in d:items[k]['p']=settings(d['p'])
                    if 'strokes' in d:items[k]['strokes']=d['strokes']
        if op=='retry':
            for k in d['ids']:
                if items[k]['status']=='error':items[k]['status']='queued';todo.put(k)
        if op=='save':library['presets'][d['name'][:32]]=settings(d['p'])
        if op=='delete':library['presets'].pop(d['name'],None)
        save()
        return {}
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def valid(self):
        return self.headers.get('Host')==f'127.0.0.1:{self.server.server_port}' and self.path.startswith('/'+TOKEN+'/')
    def send(self,data,mime='application/json',code=200):
        self.send_response(code);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store');self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'")
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def do_GET(self):
        file=self.path.split('/')[-1] or 'index.html'
        mime={'index.html':'text/html; charset=utf-8','studio.js':'text/javascript','style.css':'text/css','framing.js':'text/javascript','framing.css':'text/css'}.get(file)
        if self.valid() and mime:self.send((ROOT/'ui'/file).read_bytes(),mime)
        else:self.send_error(404)
    def do_POST(self):
        if not self.valid() or self.headers.get('Content-Type')!='application/json':return self.send_error(403)
        try:
            size=int(self.headers['Content-Length'])
            if size>16000000:raise ValueError('蒙版笔画数据过大')
            req=json.loads(self.rfile.read(size))
            result=api(req)
            if isinstance(result,bytes):self.send(result,'image/png' if req['op']=='mask' else 'image/jpeg')
            else:self.send(json.dumps(result).encode())
        except Exception as e:
            traceback.print_exc();self.send(json.dumps({'error':str(e)}).encode(),code=400)
def serve():
    load()
    for fn in [analysis_worker,export_worker]:threading.Thread(target=fn,daemon=True).start()
    srv=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    print(f'http://127.0.0.1:{srv.server_port}/{TOKEN}/',flush=True)
    srv.serve_forever()
if __name__=='__main__':serve()

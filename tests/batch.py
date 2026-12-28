import os,sys,time,shutil,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
tmp=Path(tempfile.mkdtemp(prefix='north-benchmark-'))
print(tmp,flush=True)
os.environ['NORTH_DATA']=str(tmp/'data')
import studio as s
s.library['out']=str(tmp/'out')
s.load()
for fn in (s.analysis_worker,s.export_worker):s.threading.Thread(target=fn,daemon=True).start()
s.todo.join()
key=list(s.library['items'])[0]
s.start({'ids':[key],'psd':True,'wide':True})
paths=[]
for i in range(30):
    source=s.CACHE/key/'base.jpg'
    dest=tmp/f'测试样本 {i+1}.jpg'
    shutil.copyfile(source,dest);paths.append(dest)
bad=tmp/'broken.jpg';bad.write_bytes(b'broken')
ids=s.add(paths);s.add([bad]);s.todo.join()
print(s.current()['jobs'],flush=True)
print('analysis',len(ids),s.current()['items'][-1]['status'],flush=True)
s.start({'ids':ids})
s.batch.join()
print('results',[(j['name'],j['detail']) for j in s.jobs if j['status']!='done'],len(s.jobs),flush=True)
print('jpg',len(list((tmp/'out').rglob('*.jpg'))),'psd',len(list((tmp/'out').rglob('*.psd'))))

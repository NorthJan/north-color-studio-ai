"""Local batch test. Set NORTH_TEST_IMAGE to a car image. No Photoshop needed."""
import os, sys, tempfile, shutil, threading
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
with tempfile.TemporaryDirectory(prefix='north-ratios-') as tmp:
    root=Path(tmp)
    os.environ['NORTH_DATA']=str(root/'data')
    import studio as s
    s.library['out']=str(root/'output')
    s.load()
    for worker in (s.analysis_worker,s.export_worker):
        threading.Thread(target=worker,daemon=True).start()
    s.todo.join()
    key=next(iter(s.library['items']))
    source=s.CACHE/key/'base.jpg'
    group=[shutil.copyfile(source,root/f'sample-{i}.jpg') for i in range(30)]
    ids=s.add(group)
    for i,k in enumerate(ids):
        s.api(dict(op='update', ids=[k], layout=dict(turn=i%4,flipX=bool(i%2),angle=(i%3)*1.3,
            fits={'9:16':['blur','crop','solid'][i%3]})))
    ratios=['original','19:6','9:16','3:2','16:9']
    result=s.start(dict(ids=ids,targets=ratios))
    s.batch.join()
    for j in s.jobs:assert j['status']=='done', j['detail']
    jpgs=list(Path(result['dest']).glob('*/*.jpg'))
    assert len(jpgs)==150,len(jpgs)
    for f in jpgs:
        with Image.open(f) as image:
            w,h=image.size
            if 'x' in f.parent.name:
                a,b=map(float,f.parent.name.split('x'))
                assert abs(w*b-h*a)<=max(a,b), (a,b,w,h)
            image.verify()
    print('Verified',len(jpgs),'JPGs from',len(ids),'inputs')

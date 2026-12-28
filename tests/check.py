"""Quick local mask / Photoshop test. Run from the project root."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.grade import *
from core.vision import analyze,decode
raw=Path(os.environ['NORTH_TEST_IMAGE']).expanduser().resolve()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    image,size=decode(raw,1600)
    a=(image>>8).astype('uint8')
    Image.fromarray(a).save(root/'base.jpg',quality=96,subsampling=0)
    stats=analyze(a,root)
    assert stats['score']>0
    assert all(cv.imread(str(root/(k+'.png')),0).max()>100 for k in KEYS)
    print({k:v for k,v in stats.items() if k!='hist'})
    work=root/'compose';work.mkdir()
    result=render(image,root,stats,defaults('ice'),[],work=work)
    writejpg(root/'after.jpg',result)
    print(photoshop(work,root/'test.psd'))

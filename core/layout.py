"""Persistent framing recipes. Brush strokes always stay in source coordinates."""
import math
import numpy as np
from .framing import orient, compose, suggest
from .grade import masks_for

RATIOS = ['original','19:6','16:9','9:16','3:2','2:3','4:3','3:4','4:5','1:1','2.39:1','21:9','custom','free']
LABELS = dict(original='原始比例',free='自由',custom='自定义')
FULL=[0.,0.,1.,1.]

def clamp(n,lo,hi):
    n=float(n)
    if not math.isfinite(n):raise ValueError('无效数值')
    return max(lo,min(hi,n))

def options(data):
    active=data.get('active','original')
    fit=data.get('fit','crop')
    if active not in RATIOS or fit not in ['crop','solid','blur']:raise ValueError('不支持的构图设置')
    a,b=[clamp(n,.01,10000) for n in data.get('custom',[5,4])]
    if not .05<=a/b<=20:raise ValueError('自定比例应在 1:20 至 20:1 之间')
    fits={k:v for k,v in data.get('fits',{}).items() if k in RATIOS and v in ('crop','solid','blur')}
    rects={}
    for key,rect in data.get('rects',{}).items():
        if key not in RATIOS:continue
        l,t,w,h=[clamp(n,0,1) for n in rect]
        if min(w,h)<.0001:raise ValueError('裁剪范围太小')
        rects[key]=[min(l,1-w),min(t,1-h),w,h]
    return dict(turn=int(data.get('turn',0))%4,flipX=bool(data.get('flipX')),flipY=bool(data.get('flipY')),
                angle=round(clamp(data.get('angle',0),-45,45),1),custom=[a,b],active=active,fit=fit,rects=rects,fits=fits)

def targets(d):
    keys=list(dict.fromkeys(d.get('targets',['original','2.39:1'] if d.get('wide') else ['current'])))
    if not keys or any(k not in RATIOS+['current','full'] for k in keys):raise ValueError('请选择导出比例')
    return keys

def rect_for(rect,ratio,aspect):
    l,t,w,h=rect
    if not ratio:return list(rect)
    # Keep approximate relative area and center when synchronizing across cameras.
    r=ratio/aspect
    nw=min(1.,r,math.sqrt(w*h*r));nh=nw/r
    return [clamp(l+(w-nw)/2,0,1-nw),clamp(t+(h-nh)/2,0,1-nh),nw,nh]

class Plan:
    def __init__(self,item,folder,cfg):
        self.cfg=options(cfg)
        turn=self.cfg['turn']
        w,h=item['w'],item['h']
        self.aspect=h/w if turn%2 else w/h
        self.masks=None
        self.item,self.folder=item,folder

    def regions(self):
        if self.masks is None:
            w,h=self.item['w'],self.item['h']
            scale=min(1,900/max(w,h))
            masks=masks_for(self.folder,self.item['strokes'],(max(1,round(h*scale)),max(1,round(w*scale))))
            self.masks=[orient(masks[k],self.cfg) for k in ['car','wheel','light']]
        return self.masks

    def frame(self,key):
        cfg=self.cfg
        if key=='current':key=cfg['active']
        if key=='full':return dict(rect=FULL,ratio=self.aspect,fit='crop',label='全幅',risk=False,coverage=1)
        fit=cfg['fits'].get(key,cfg['fit']) if key!='free' else 'crop'
        ratio=self.aspect
        if key=='custom':ratio=cfg['custom'][0]/cfg['custom'][1]
        elif key=='free':ratio=0.
        elif key!='original':
            x,y=key.split(':');ratio=float(x)/float(y)
        label=LABELS.get(key,key.replace(':','x'))
        if key=='custom':label+=f"_{cfg['custom'][0]:g}x{cfg['custom'][1]:g}"
        manual=cfg['rects'].get(key)
        auto=manual is None and fit=='crop' and ratio and abs(ratio-self.aspect)>1e-7
        if auto:manual=suggest(*self.regions(),ratio)['rect']
        rect=rect_for(manual or FULL,ratio,self.aspect) if fit=='crop' else FULL
        coverage=1.;risk=False
        if rect[2]<.999 or rect[3]<.999:
            for i,m in enumerate(self.regions()):
                h,w=m.shape; l,t,r,b=rect
                total=np.sum(m,dtype=np.float64)
                if total<255:continue
                part=m[round(t*h):round((t+b)*h),round(l*w):round((l+r)*w)]
                frac=float(part.sum()/total)
                if i==0:coverage=frac
                if frac<.985:risk=True
        return dict(rect=rect,ratio=ratio,fit=fit,label=label,risk=risk,coverage=coverage)

    def outputs(self,image,keys):
        source=orient(image,self.cfg)
        for key in keys:
            frame=self.frame(key)
            if key=='current':frame['label']='当前构图'
            result=compose(source,frame['rect'],frame['ratio'],frame['fit'])
            yield frame,result

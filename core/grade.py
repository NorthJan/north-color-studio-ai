import cv2 as cv, numpy as np
from PIL import Image,ImageCms
from .vision import KEYS
import tifffile, json, subprocess, shutil, tempfile, os
from pathlib import Path

ICC=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
PRESETS={
# name, contrast, temperature, saturation, backdrop, split, highlight, texture, vignette, grain
 'ice':('冷蓝电影',23,2,-4,87,55,20,27,36,9),
 'gold':('黑金质感',32,16,-18,78,-42,36,29,35,12),
 'steel':('德系工业',32,-7,-25,58,35,23,53,21,5),
 'film':('日系胶片',-16,11,-14,22,12,22,9,12,32),
 'track':('暗黑性能',40,-5,-3,83,39,23,49,44,15),
 'clean':('商业纯净',8,0,0,13,0,19,18,4,0),
 'night':('夜景霓虹',29,-9,18,55,85,25,28,27,12),
 'neutral':('中性起点',0,0,0,0,0,0,0,0,0)}
PARAMS=['contrast','temperature','saturation','backdrop','split','lift','texture','vignette','grain']
def defaults(style):
    return dict(zip(PARAMS,PRESETS[style][1:]),style=style,amount=100,auto=True,exposure=0,protect=80,bodyEV=0,wheelEV=0,glassEV=0,lightEV=0)
def settings(user):
    d=defaults(user.get('style','ice'))
    for k in d:
        if k not in user or k=='style':continue
        if k=='auto':d[k]=bool(user[k]);continue
        limit=2 if k=='exposure' or k.endswith('EV') else 100
        d[k]=min(limit,max(-limit if k.endswith('EV') or k in ['contrast','temperature','exposure','saturation','split'] else 0,float(user[k])))
    return d

def masks_for(folder,strokes,shape):
    h,w=shape
    masks={k:cv.imread(str(folder/(k+'.png')),0) for k in KEYS}
    for line in strokes:
        k=line['key'];m=masks[k];a,b=m.shape
        pts=np.int32(np.clip(line['points'],0,1)*[b-1,a-1])
        thick=max(1,round(float(line['width'])*max(a,b)))
        value=0 if line['erase'] else 255
        if len(pts)==1:cv.circle(m,tuple(pts[0]),thick//2,value,-1,cv.LINE_AA)
        else:cv.polylines(m,[pts],False,value,thick,cv.LINE_AA)
        if k!='car' and value:cv.max(masks['car'],m,dst=masks['car'])
    vehicle=masks['car']
    for k,m in masks.items():
        if k!='car':m=np.minimum(m,vehicle)
        masks[k]=cv.resize(cv.GaussianBlur(m,(0,0),max(.8,max(m.shape)/1250)*(1 if k=='car' else 2.1)),(w,h))
    return masks

def rgb8(x):return np.clip(x*255+.5,0,255).astype('uint8')
def writejpg(file,x,q=95):
    Image.fromarray(rgb8(x)).save(file,quality=q,subsampling=0,icc_profile=ICC)
def tiff(file,x):
    tifffile.imwrite(file,np.clip(x*65535+.5,0,65535).astype('uint16'),photometric='rgb',iccprofile=ICC,metadata=None)
def sat(x,s):
    y=cv.cvtColor(x,cv.COLOR_RGB2GRAY)[:,:,None]
    return (x-y)*s+y
def limit(x):return np.clip(x,0,1,out=x)
def render(img,folder,meta,p,strokes,stage=5,work=None,progress=lambda _:None):
    p=settings(p)
    x=img.astype('float32')/65535
    h,w=x.shape[:2]
    if work:tiff(work/'0.tif',x)
    if stage==0 or (not work and not p['amount']):return x
    masks=masks_for(folder,strokes,(h,w))
    car=masks['car'].astype('float32')/255
    detected=bool(car.max()>.2)
    f=p['amount']*.01
    def apply(n,z):
        nonlocal x
        limit(z)
        z=cv.addWeighted(x,1-f,z,f,0)
        if work:tiff(work/(str(n)+'.tif'),(z-x)*.5+.5)
        x=z
    progress('校准曝光与白平衡')
    ev=p['exposure']+(meta['ev'] if p['auto'] else 0)
    temp=(p['temperature']+(meta['wb'] if p['auto'] else 0))*.0033
    # Soft shoulder, with a highlight rolloff to avoid clipping.
    z=x*(2**ev)
    if ev>0:z=z/(1+z*max(0,1-2**(-ev))*x)
    z=z*np.array([1+temp,1,1-temp],np.float32)
    z=z+p['contrast']*.009*(z-.43)*z*(1-z)*2.1
    if p['style']=='film':z=z*.93+.043
    apply(1,sat(z,1+p['saturation']*.01));del z
    if stage==1:return x
    progress('调整车间与地面')
    if detected:
        depth=p['backdrop']*.01
        y=cv.cvtColor(x,cv.COLOR_RGB2GRAY)
        weight=(1-car)*depth
        # Desaturate distracting equipment; reserve highlights near light sources.
        dim=.79-.58*np.clip((y-.84)/.16,0,1)**2
        z=sat(x,1-weight[:,:,None]*.78)
        z*=1-(weight*dim)[:,:,None]
        cast=p['split']*.01
        z*=1+weight[:,:,None]*np.float32([-.29*cast,.009*cast,.19*cast])
        apply(2,z);del z,y,dim,weight
    else:apply(2,x.copy())
    if stage==2:return x
    progress('分离明暗色调')
    y=cv.cvtColor(x,cv.COLOR_RGB2GRAY)
    protect=np.maximum(car*.65,masks['paint']/np.float32(255))*(p['protect']*.01)
    shadow=np.float32([-.064,.019,.067] if p['style']!='night' else [.043,-.042,.14])
    bright=np.float32([.079,.016,-.112] if p['split']>=0 else [-.12,-.025,.14])
    k=(1-protect)*p['split']*.01
    z=x+(k*(1-y)*(.36+2*y))[:,:,None]*shadow + (k*y**3)[:,:,None]*bright
    if p['style'] in ['ice','track','night']:
        z+=np.maximum(0,x[:,:,2]-x[:,:,0])[:,:,None]*car[:,:,None]*np.float32([-.015,-.012,.072])
    apply(3,z);del z,k,protect,y
    if stage==3:return x
    progress('提亮车身与金属细节')
    y=cv.cvtColor(x,cv.COLOR_RGB2GRAY)
    amount=p['lift']*.01
    wheel=masks['wheel'].astype('float32')/255
    glass=masks['glass'].astype('float32')/255
    light=masks['light'].astype('float32')/255
    paint=masks['paint'].astype('float32')/255
    z=x*(1+(amount*(.56*car+.65*wheel+.21*paint+.32*light)*(1-y))[:,:,None])
    z+=((y-cv.GaussianBlur(y,(0,0),max(1.2,w/1150)))*p['texture']*.017*(.75*car+wheel*.65+light))[:,:,None]
    z+=(amount*glass*y)[:,:,None]*np.float32([.23,.055,-.19])
    local=paint*p['bodyEV']+wheel*p['wheelEV']+glass*p['glassEV']+light*p['lightEV']
    if np.any(local):
        z*=np.exp2(local)[:,:,None]
    del local
    apply(4,z);del z,wheel,glass,paint,light,y
    if stage==4:return x
    progress('柔光与胶片颗粒')
    yy,xx=np.ogrid[-1:1:complex(h),-1:1:complex(w)]
    r=xx.astype('float32')**2+yy.astype('float32')**2
    falloff=1-np.minimum(1,r*.66)**1.45*(p['vignette']*.009)
    z=x*falloff[:,:,None]
    if p['grain']>0:
        z+=np.random.default_rng(168).standard_normal((h,w,1),dtype='float32')*(p['grain']*.00036)
    if p['style'] not in ('neutral','clean'):
        small=cv.resize(x,(max(1,w//5),max(1,h//5)),interpolation=cv.INTER_AREA)
        glow=cv.GaussianBlur(np.maximum(small-.78,0),(0,0),max(1,w/850))
        z+=cv.resize(glow,(w,h))*.21
        z=z*.981+np.float32([.014,.021,.026])
    apply(5,z)
    if work:
        for key,m in masks.items():
            if m.max()>0:cv.imwrite(str(work/(key+'.png')),m)
    return x

def photoshop(work,target):
    script=work/'compose.jsx'
    shutil.copyfile(Path(__file__).with_name('compose.jsx'),script)
    result=subprocess.run(['osascript','-e','on run argv','-e','set jsFile to POSIX file (item 1 of argv)','-e','with timeout of 1200 seconds','-e','tell application "Adobe Photoshop 2027" to do javascript file jsFile','-e','end timeout','-e','end run',str(script)],capture_output=True,text=True,timeout=1230)
    if not result.stdout.startswith('OK 6 ') or not (work/'North.psd').exists():
        raise RuntimeError('Photoshop '+(result.stdout+result.stderr).strip()[:270])
    shutil.move(work/'North.psd',target)
    return result.stdout

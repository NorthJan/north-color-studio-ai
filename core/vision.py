from pathlib import Path
import cv2 as cv, numpy as np, onnxruntime as ort
import subprocess, tempfile, threading
from PIL import Image
from functools import lru_cache

HERE=Path(__file__).parent.resolve()
RAW={'.arw','.nef','.nrw','.cr2','.cr3','.dng','.raf','.rw2','.orf','.pef','.srw'}
FORMATS=RAW|{'.jpeg','.jpg','.tif','.tiff','.png','.heic','.webp'}
KEYS=['car','paint','wheel','glass','light']
cv.setNumThreads(4)
def decode(path,limit=0):
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'image.tif'
        raw=path.suffix.lower() in RAW
        r=subprocess.run([HERE/'decode',path,f,str(limit),'raw' if raw else 'rgb'],capture_output=True,timeout=100)
        if r.returncode==0:
            w,h=map(int,r.stdout.split())
            a=cv.imread(str(f),-1)
            if a is not None:
                return cv.cvtColor(a,cv.COLOR_BGRA2RGB if a.shape[-1]==4 else cv.COLOR_BGR2RGB),(w,h)
        if raw:
            import rawpy
            with rawpy.imread(str(path)) as f:
                rgb=f.postprocess(use_camera_wb=True,output_bps=16,output_color=rawpy.ColorSpace.sRGB)
        else:
            from PIL import ImageOps
            rgb=np.asarray(ImageOps.exif_transpose(Image.open(path)).convert('RGB')).astype(np.uint16)*257
        h,w=rgb.shape[:2]
        if limit and max(w,h)>limit:
            rgb=cv.resize(rgb,(round(w*limit/max(w,h)),round(h*limit/max(w,h))),interpolation=cv.INTER_AREA)
        return rgb,(w,h)

@lru_cache(maxsize=1)
def detector():
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    return ort.InferenceSession(str(HERE/'vehicle.onnx'),opt,providers=['CPUExecutionProvider'])
def vehicle(rgb):
    h,w=rgb.shape[:2]
    s=640/max(w,h)
    nw,nh=round(w*s),round(h*s)
    t,l=(640-nh)//2,(640-nw)//2
    frame=np.full((640,640,3),114,np.uint8)
    frame[t:t+nh,l:l+nw]=cv.resize(rgb,(nw,nh))
    net=detector()
    pred,proto=net.run(None,{net.get_inputs()[0].name:cv.dnn.blobFromImage(frame,1/255)})
    a=pred[0].T
    score=a[:,[6,9,11]].max(1)
    idx=score>=.27
    if not idx.any():return np.zeros((h,w),np.uint8),0
    row=a[idx][np.argmax(score[idx]*np.sqrt(np.maximum(0,a[idx,2]*a[idx,3])))]
    conf=float(max(row[6],row[9],row[11]))
    x,y,bw,bh=row[:4]
    m=(row[84:]@proto[0].reshape(32,-1)).reshape(160,160)
    m=cv.resize(m,(640,640))
    yy,xx=np.ogrid[:640,:640]
    m[(abs(xx-x)>bw*.52)|(abs(yy-y)>bh*.52)]=-20
    mask=cv.resize(m[t:t+nh,l:l+nw],(w,h))
    return (mask>0).astype(np.uint8)*255,conf

def analyze(rgb,folder):
    mask,confidence=vehicle(rgb)
    refined=False
    warnings=[]
    if confidence:
        try:
            subprocess.run([HERE/'subject',folder/'base.jpg',folder/'vision.png'],timeout=35,check=True,capture_output=True)
            b=cv.imread(str(folder/'vision.png'),0)
            overlap=((mask>127)&(b>127)).sum()/max(1,((mask>127)|(b>127)).sum())
            if overlap>.70:
                mask=b;refined=True
        except Exception: pass
    if confidence<.45: warnings.append('主体置信度低，请检查蒙版' if confidence else '未检测到车辆，仅全局调色')
    results={}
    if confidence:
        try:
            from engine.parts import predict
            results=predict(rgb.copy(),mask.copy())
        except Exception as e: warnings.append('部件分析不可用 '+str(e)[:100])
    masks={'car':mask}
    for key in KEYS[1:]:
        p=results.get(key,np.zeros_like(mask))
        masks[key]=np.minimum(p,mask).astype(np.uint8)
    for key,m in masks.items():cv.imwrite(str(folder/(key+'.png')),m)
    if confidence and not any(np.max(masks[k])>100 for k in ['glass','wheel','light']):warnings.append('部件待检查')
    # Metering favors the car while reserving headroom for bright speculars.
    x=rgb[::4,::4].astype('float32')/255
    y=cv.cvtColor(x,cv.COLOR_RGB2GRAY)
    zone=y[mask[::4,::4]>127]
    mid=float(np.percentile(zone if zone.size else y,62))
    high=float(np.percentile(y,99.7))
    ev=np.clip(.32*np.log2(.39/max(.045,mid))-.25*max(0,high-.95),-.7,.8)
    neutrals=x[(np.ptp(x,axis=2)<.115)&(y>.34)&(y<.92)]
    wb=0 if len(neutrals)<48 else float(np.clip(np.mean(neutrals[:,2]-neutrals[:,0])*110,-12,12))
    return dict(score=round(100*confidence),refined=refined,ev=round(float(ev),2),wb=round(wb),warning=' · '.join(warnings),high=round(high*100),hist=[np.histogram(x[:,:,i],bins=96,range=(0,1))[0].tolist() for i in range(3)])

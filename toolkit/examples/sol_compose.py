import numpy as np, cv2
from PIL import Image
raw=np.asarray(Image.open("/home/claude/wc/sol_raw.png").convert("RGB"),np.float32); h,w=raw.shape[:2]
# clean paper canvas from the bare top-right area
P=raw[20:820,372:1004]; row=np.hstack([P,P[:,::-1]])[:,:w]; can=np.vstack([row,row[::-1]])[:h]
Image.fromarray(cv2.resize(can,(1080,1350),interpolation=cv2.INTER_CUBIC).clip(0,255).astype(np.uint8)).save("/home/claude/wc/sol_canvas.png")
pap=np.median(P.reshape(-1,3),axis=0)
d=np.abs(cv2.GaussianBlur(raw,(0,0),0.8)-pap).max(2)
def biggest(th,x0,x1,y0,y1,fill):
    m=np.zeros((h,w),np.uint8); m[y0:y1,x0:x1]=(d[y0:y1,x0:x1]>th)
    n,l,st,_=cv2.connectedComponentsWithStats(m); m=(l==1+np.argmax(st[1:,4])).astype(np.uint8)
    if fill: c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); m=cv2.drawContours(np.zeros_like(m),c,-1,1,-1)
    return m
leaf=biggest(30,60,365,0,1262,True)
la=cv2.GaussianBlur(leaf.astype(np.float32),(0,0),0.9); la=np.clip((la-0.35)/0.6,0,1)
np.save("/home/claude/wc/sol_leaf.npy",np.dstack([raw,la*255])[:1270,60:372].astype(np.float32))
b=biggest(11,590,965,840,1215,True); bm=cv2.GaussianBlur(cv2.dilate(b,np.ones((3,3))).astype(np.float32),(0,0),1.2)
pig=np.clip(1+(raw/pap-1)*bm[...,None],0,1.05)
np.save("/home/claude/wc/sol_bird.npy",pig[840:1215,590:965].astype(np.float32)); np.save("/home/claude/wc/sol_birdm.npy",biggest(45,590,965,840,1160,True)[840:1215,590:965].astype(np.float32))
print(pap)

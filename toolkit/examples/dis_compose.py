import numpy as np, cv2
from PIL import Image
raw=np.asarray(Image.open("/home/claude/wc/dis_raw.png").convert("RGB"),np.float32); h,w=raw.shape[:2]
top=raw[:800]; can=np.vstack([top,top[::-1]])[:1280]
Image.fromarray(cv2.resize(can,(1080,1350),interpolation=cv2.INTER_CUBIC).clip(0,255).astype(np.uint8)).save("/home/claude/wc/dis_canvas.png")
# paper estimate and pure pigment (1 = bare paper)
S=raw[800:1200]; sm=cv2.GaussianBlur(S,(0,0),0.8)
bg=np.zeros((400,w),np.float32); bg[:30]=1; bg[375:]=1; bg[:,:30]=1; bg[:,470:560]=1; bg[:,990:]=1
def one(z): return cv2.GaussianBlur(S*bg[...,None],(0,0),z)/np.maximum(cv2.GaussianBlur(bg,(0,0),z),1e-4)[...,None]
pl=one(70); d=np.abs(cv2.GaussianBlur(S,(0,0),1.2)-pl).max(2)
ink=(d>9).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(ink); keep=np.isin(l,[i for i in range(1,n) if st[i,4]>400]).astype(np.uint8)
hull=cv2.morphologyEx(keep,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
m=cv2.GaussianBlur(cv2.dilate(hull,np.ones((3,3))).astype(np.float32),(0,0),1.0)
pig=1+(S/pl-1)*m[...,None]; pig=np.clip(pig,0,1.06)
for k,(a,b) in enumerate(((20,500),(530,1010))): np.save(f"/home/claude/wc/dis_cup{k}.npy",pig[:,a:b].astype(np.float32))
print(pl.min(),pl.max(),keep.mean())

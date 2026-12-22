import numpy as np, cv2
from PIL import Image
raw=np.asarray(Image.open("/home/claude/wc/two_raw.png").convert("RGB"),np.float32); h,w=raw.shape[:2]
pap=np.median(raw[:140].reshape(-1,3),axis=0); d=np.abs(cv2.GaussianBlur(raw,(0,0),0.8)-pap).max(2)
for nm,x0,x1 in (("A",140,600),("B",880,1440)):
    m=np.zeros((h,w),np.uint8); m[150:840,x0:x1]=d[150:840,x0:x1]>17
    n,l,s,_=cv2.connectedComponentsWithStats(m); m=(l==1+np.argmax(s[1:,4])).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); m=cv2.drawContours(np.zeros_like(m),c,-1,1,-1)
    a=np.clip((cv2.GaussianBlur(m.astype(np.float32),(0,0),1.0)-.3)/.6,0,1)
    np.save(f"/home/claude/wc/two_{nm}.npy",np.dstack([raw,a*255])[130:850,x0:x1].astype(np.float32))

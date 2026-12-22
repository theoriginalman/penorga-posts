import numpy as np, cv2
from PIL import Image
raw=np.asarray(Image.open("/home/claude/wc/cat_raw.png").convert("RGB"),np.float32); h,w=raw.shape[:2]
pap=np.median(raw[:80].reshape(-1,3),axis=0); d=np.abs(cv2.GaussianBlur(raw,(0,0),0.8)-pap).max(2)
def cut(x0,x1,y0,y1,seeds,extra=None,th=20):
    low=(d[y0:y1,x0:x1]<th).astype(np.uint8); n,l=cv2.connectedComponents(low,connectivity=4)
    bg=np.isin(l,[l[sy-y0,sx-x0] for sx,sy in seeds]+[l[0,0]]); m=(~bg).astype(np.uint8)
    n,l,s,_=cv2.connectedComponentsWithStats(m); m=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
    if extra: extra(m)
    a=np.clip((cv2.GaussianBlur(m.astype(np.float32),(0,0),0.9)-.35)/.6,0,1)
    return np.dstack([raw[y0:y1,x0:x1],a*255]).astype(np.float32)
np.save("/home/claude/wc/cat_K.npy",cut(120,810,80,890,[(400,300)],lambda m:cv2.ellipse(m,(402-120,431-80),(171,30),0,0,360,1,-1)))
np.save("/home/claude/wc/cat_L.npy",cut(960,1350,185,400,[]))
np.save("/home/claude/wc/cat_S.npy",cut(890,1430,555,870,[(1060,645),(1235,645),(1005,760),(1290,800)]))
P=raw[10:90]; 

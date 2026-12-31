import sys; sys.path.insert(0,"../toolkit")
import numpy as np, cv2
from book_page import still
r=cv2.imread("lens_raw.png").astype(np.float32)
# full-width cone: a lens gathers light from its whole face, not from one spot
S=4; m=np.zeros((1024,1536),np.float32)
A,B,F=np.array([684,128.]),np.array([548,268.]),np.array([937,397.])
yy,xx=np.mgrid[0:1024,0:1536].astype(np.float32)
n=F-(A+B)/2; L=np.hypot(*n); n/=L; p=np.array([-n[1],n[0]])
u=((xx-F[0])*-n[0]+(yy-F[1])*-n[1])/L; v=(xx-F[0])*p[0]+(yy-F[1])*p[1]
wA=(A-F)@p; wB=(B-F)@p; lo,hi=min(wA,wB),max(wA,wB)
c=v-(lo+hi)/2*u; w=np.maximum((hi-lo)/2*u,1.5)
prof=np.clip((1.05-np.abs(c)/w)/.35,0,1); prof=prof*prof*(3-2*prof)
al=(u>0)*np.clip((1-u)/.12,0,1)*prof*(.10+.16*np.exp(-u*3))
g=cv2.GaussianBlur(np.random.default_rng(3).normal(0,1,(1024,1536)).astype(np.float32),(0,0),3); g/=g.std()
al=cv2.GaussianBlur((al*(1+.10*g)).astype(np.float32),(0,0),1.5)[...,None]
o=255-(255-r)*(1-al*np.array([.62,.82,1.],np.float32))
cv2.imwrite("lens_fix.png",np.clip(o,0,255).astype(np.uint8))
still("lens_fix.png",(0,20,1310,894),["Thinking too deeply about life","makes it impossible to live it."],None,"Penorga_Thinking_Too_Deeply.png",.86)

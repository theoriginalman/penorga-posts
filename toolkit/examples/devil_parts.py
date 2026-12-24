import numpy as np, cv2
from PIL import Image
R=np.asarray(Image.open("devil_raw.png").convert("RGB")).copy(); H,W=R.shape[:2]; bgr=R[...,::-1].copy()
# ---- the mask, cut out along its edge
def poly(p): m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array(p,np.int32)],255); return m
head=[(716,232),(745,222),(790,226),(830,246),(850,290),(862,300),(858,350),(840,410),(812,450),(770,490),(735,517),(712,514),(690,490),(676,430),(666,370),(672,300),(690,262)]
hornL=[(702,156),(708,165),(702,190),(712,215),(724,236),(716,256),(696,266),(680,248),(672,215),(682,178)]
hornR=[(872,197),(881,215),(880,250),(870,280),(850,300),(828,300),(816,276),(822,262),(845,250),(862,225)]
P=cv2.bitwise_or(cv2.bitwise_or(poly(head),poly(hornL)),poly(hornR)); g=np.full((H,W),cv2.GC_BGD,np.uint8); g[cv2.dilate(P,np.ones((9,9),np.uint8))>0]=cv2.GC_PR_BGD; g[P>0]=cv2.GC_PR_FGD; g[cv2.erode(P,np.ones((13,13),np.uint8))>0]=cv2.GC_FGD
cv2.grabCut(bgr,g,None,np.zeros((1,65)),np.zeros((1,65)),6,cv2.GC_INIT_WITH_MASK); m=np.isin(g,(1,3)).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); n,l,s,_=cv2.connectedComponentsWithStats(m); m=(l==1+np.argmax(s[1:,4])).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
m=cv2.bitwise_or(m,(cv2.bitwise_or(poly(hornL),poly(hornR))>0).astype(np.uint8))
a=cv2.GaussianBlur(cv2.erode(cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))|cv2.erode(cv2.bitwise_or(poly(hornL),poly(hornR))//255,np.ones((2,2),np.uint8)),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))).astype(np.float32),(0,0),1.); np.save("devil_mask.npy",np.dstack([R.astype(np.float32),a*255])[140:530,650:900])
# ---- the mirror without it: the hidden side of the oval frame is the other side turned half way round
C=(943.5,410.); rot=cv2.warpAffine(R,cv2.getRotationMatrix2D(C,180,1),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
np.save("devil_rot.npy",rot)
v=R.copy(); v[m>0]=(0,255,0); Image.fromarray(np.hstack([v[40:760,600:1240],rot[40:760,600:1240],cv2.addWeighted(R,.5,rot,.5,0)[40:760,600:1240]])).save("dv.png")

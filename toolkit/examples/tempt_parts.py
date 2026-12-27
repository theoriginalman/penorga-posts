import sys; sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
# parts for "I can resist everything except temptation": empty wall, cat, foreleg, apple skin
A=np.asarray(Image.open("cat_raw.png").convert("RGB"),np.float32); B=np.asarray(Image.open("parts_raw.png").convert("RGB"),np.float32); h,w=A.shape[:2]; rng=np.random.default_rng(3); EDGE=631
OUT=[(180,640),(200,600),(225,565),(245,530),(262,500),(280,470),(289,440),(283,400),(284,360),(291,330),(303,300),(298,250),(295,200),(297,163),(310,156),(335,167),(365,193),(392,214),(430,217),(500,216),(525,209),(560,179),(590,159),(612,158),(614,200),(610,260),(607,295),(619,330),(621,380),(613,420),(603,450),(613,480),(632,505),(647,545),(664,585),(682,610),(688,640)]
z=np.zeros((h,w),np.uint8); cv2.fillPoly(z,[np.array(OUT,np.int32)],255)
el=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
body=cv2.GaussianBlur(cv2.dilate(z,el(13)),(0,0),3).astype(np.float32)/255
lum=A@np.array((.3,.59,.11),np.float32); loc=cv2.medianBlur(np.clip(lum,0,255).astype(np.uint8),13).astype(np.float32)
wm=np.zeros((h,w),np.float32); wm[375:575,195:300]=1; wm[375:560,600:700]=1; wm=cv2.GaussianBlur(wm,(0,0),4)
wh=np.clip((cv2.GaussianBlur(lum,(0,0),.6)-loc-7)/16,0,1)*wm; wh=np.maximum(wh,.0)
al=np.clip(np.maximum(body,wh),0,1)
hole=np.maximum(cv2.dilate(z,el(41)),(cv2.dilate((wh>.12).astype(np.uint8),el(7))*255)); hole[EDGE+2:]=0
# wall behind the cat: smooth light from the painting, brushwork borrowed from the empty side
m=(hole==0).astype(np.float32); m[EDGE-4:]=0; X=A*m[...,None]; s=120.; acc=np.zeros_like(A); wt=np.zeros((h,w,1),np.float32); base=None
for s in (160,80,40,20,10):
    n=cv2.GaussianBlur(X,(0,0),s); d=cv2.GaussianBlur(m,(0,0),s)[...,None]; v=n/np.maximum(d,1e-4); c=np.clip(d*6-.4,0,1); base=v if base is None else base*(1-c)+v*c
src=A[60:620,760:1160]; rat=src/np.maximum(cv2.GaussianBlur(src,(0,0),14),3); rat=np.concatenate([rat,rat[:,::-1]],1)[:560,:700]; R_=np.ones_like(A); R_[70:630,110:810]=1+(rat-1)*.8
fill=np.clip(base*R_,0,255); a=cv2.GaussianBlur(hole.astype(np.float32)/255,(0,0),5)[...,None]; a=np.maximum(a,(hole[...,None]>0)*1.); a=cv2.GaussianBlur(a,(0,0),2)[...,None]
PL=A*(1-a)+fill*a; PL[EDGE:]=A[EDGE:]
np.save("plate.npy",PL.astype(np.float32)); np.save("cat.npy",np.dstack([A,al]).astype(np.float32))
Image.fromarray(PL.astype(np.uint8)).save("plate.png")
# foreleg: axis laid flat, tip at the right, lit like the room
spr=cutout(B,(8,1010,250,700),16); y0,x0=250,8; a_=(spr[...,3]>128).astype(np.uint8); Yg,Xg=np.mgrid[0:450,0:1002]; blk=sm(490,462,Xg+(Yg-130)*.5); dst=cv2.distanceTransform(a_,cv2.DIST_L2,5)   # no paper left in the fur: edge colours come from inside
paper=np.median(B[:60].reshape(-1,3),0).mean(); mat=np.maximum(np.clip((paper-spr[...,:3].mean(2)-25)/150,0,1),sm(12,20,dst)); spr[...,3]*=(1-blk)+blk*mat
for n_,w_ in ((15,blk>.5),(9,blk<=.5)): b_=((cv2.erode(a_,np.ones((n_,n_),np.uint8))==0)&w_).astype(np.uint8); g_=cv2.inpaint(np.clip(spr[...,:3],0,255).astype(np.uint8),(b_&(cv2.dilate(a_,np.ones((5,5),np.uint8)))),5,cv2.INPAINT_TELEA).astype(np.float32); spr[...,:3]=np.where((b_>0)[...,None],g_,spr[...,:3])
ang=math.degrees(math.atan2(590-418,968-23)); M=cv2.getRotationMatrix2D((960-x0,588-y0),ang,1.); M[:,2]+=(1000-(960-x0),180-(588-y0))
q=spr.copy(); q[...,:3]*=q[...,3:]/255; q=cv2.warpAffine(q,M,(1040,360),flags=cv2.INTER_AREA); LG=np.dstack([q[...,:3]/np.maximum(q[...,3:]/255,1e-3),q[...,3]/255])
rgb=LG[...,:3]; L=rgb.mean(2,keepdims=True)/255; t=np.array((.80,.735,.625),np.float32); rgb=rgb*t*(.62+.42*L); vv=np.arange(360)[:,None,None]; LG[...,:3]=np.clip(rgb,0,255)
e=cv2.erode(LG[...,3],np.ones((3,3))); al_=cv2.GaussianBlur(np.clip(LG[...,3]*.3+e*.7,0,1),(0,0),1.5); LG[...,3]=np.clip(al_*1.08-.04,0,1); ds=cv2.distanceTransform((LG[...,3]>.5).astype(np.uint8),cv2.DIST_L2,5); LG[...,:3]*=(.70+.30*sm(0,15,ds))[...,None]; np.save("leg.npy",LG.astype(np.float32))
Image.fromarray(np.clip(LG[...,:3]*LG[...,3:]+60*(1-LG[...,3:]),0,255).astype(np.uint8)).save("leg.png")
# apple skin, seen from the stem, with the painted light taken out
cx,cy,r=1285,497,193.; T=B[int(cy-200):int(cy+200),int(cx-200):int(cx+200)].copy(); yy,xx=np.mgrid[0:400,0:400]-200.; rr=np.hypot(xx,yy); ph=np.arctan2(yy,xx); l=cv2.GaussianBlur(T.mean(2),(0,0),12)
co=np.stack([np.ones_like(ph),np.cos(ph)*rr/193,np.sin(ph)*rr/193,(rr/193)**2],2); k=(rr<186)&(rr>45); c,_,_,_=np.linalg.lstsq(co[k],l[k],rcond=None); f=np.maximum(co@c,30)/c[0]; f0=(co[...,[0,3]]@c[[0,3]])/c[0]; T=T/np.clip(f,.4,2)[...,None]*np.clip(f0,.75,1.2)[...,None]
np.save("skin.npy",np.clip(T,0,255).astype(np.float32)); Image.fromarray(np.clip(T,0,255).astype(np.uint8)).save("skin.png")

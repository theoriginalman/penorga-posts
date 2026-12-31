import sys; sys.path[:0]=["../toolkit"]
from base import *
import book_page, ctypes
MODE=sys.argv[1] if len(sys.argv)>1 else ""
OUT="Penorga_Two_Shadows"; X0,Y0,PW,PH=64,548,952,635; G=.86; SS=2; W,H=PW*SS,PH*SS; K=W/1536.
if not os.path.exists(OUT+".png") or MODE=="still": book_page.still("corner_raw.png",(0,0,1536,1024),["Everything we hear is an opinion,","not a fact.","Everything we see is a perspective,","not the truth."],None,OUT+".png",G,204)
P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s); GAM=255*(np.arange(0,2561)/2560.)**G
room=cv2.resize(np.asarray(Image.open("corner_raw.png").convert("RGB")),(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32); stone=np.asarray(Image.open("stone_raw.png").convert("RGB")).astype(np.float32)
# ---- the camera that sees this corner: walls at 45 degrees, floor lines and corner read off the painting
F,DC=1700.,7.; HZ=815-.24*F; HC=.24*DC; s_=math.sqrt(.5); eL,eR=np.array((-s_,0,-s_)),np.array((s_,0,-s_)); COR=np.array((0,-HC,DC)); UP=np.array((0,1.,0))
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); px,py=(xx+.5)/K,(yy+.5)/K; RAY=np.stack([(px-768)/F,-(py-HZ)/F,np.ones_like(px)],-1).astype(np.float32)
def hitplane(n,c): return (np.dot(c,n)/np.maximum(np.abs(RAY@n.astype(np.float32)),1e-6)*np.sign(RAY@n.astype(np.float32)))
tl,tr,tf=hitplane(eR,COR),hitplane(eL,COR),hitplane(UP,COR); wall=np.where(px<768,tl,tr); fl=(tf>0)&(tf<wall); T=np.where(fl,tf,wall); PT=RAY*T[...,None]; NM=np.where(fl[...,None],UP,np.where((px<768)[...,None],eR,eL)).astype(np.float32)
# ---- the stone: a cylinder as long as it is wide, hanging from one cord, axis square to the left wall
R_=.39; c_=2.12; CEN=COR+c_*eL+c_*eR+np.array((0,1.80,0)); AX=eR
def sdf(p):
    o=p-CEN; a=o@AX; r=np.linalg.norm(o-a[...,None]*AX,axis=-1); e=.016; q=np.stack([r-(R_-e),np.abs(a)-(R_-e)],-1); return np.minimum(q.max(-1),0)+np.linalg.norm(np.maximum(q,0),axis=-1)-e
t=np.full(px.shape,2.6,np.float32); ok=(np.abs(px-768)<430)&(np.abs(py-HZ)<430); idx=np.nonzero(ok); ry=RAY[idx]; tt=t[idx]; d=np.ones(len(tt))
for _ in range(90): d=sdf(ry*tt[:,None]); tt=tt+np.clip(d,-.1,.4)
hit=(np.abs(d)<2e-3)&(tt<6); STN=np.zeros(px.shape,bool); STN[idx]=hit; ps=(ry*tt[:,None])[hit]
eps=2e-3; ns=np.stack([sdf(ps+np.eye(3)[k]*eps)-sdf(ps-np.eye(3)[k]*eps) for k in range(3)],-1); ns/=np.linalg.norm(ns,axis=-1,keepdims=True)
o=ps-CEN; a=o@AX; rad=o-a[:,None]*AX; Bx=np.cross(UP,AX); th=np.arctan2(rad@UP,rad@Bx); r=np.linalg.norm(rad,axis=-1); cap=np.clip((np.abs(ns@AX)-.5)/.3,0,1)
sm3=cv2.GaussianBlur(stone,(0,0),1.1); SCL=760.
def tex(im,u,v):
    from scipy.ndimage import map_coordinates as mc
    m=lambda w,n:np.abs((w%(2*n-2))-(n-1)); q=np.stack([m(v,1024),m(u,1536)]); return np.stack([mc(im[...,k],q,order=1) for k in range(im.shape[2])],-1).astype(np.float32) if im.ndim==3 else mc(im,q,order=1).astype(np.float32)
side=(700+th*R_*SCL,500+a*SCL); face=(560+(rad@Bx)*SCL,470-(rad@UP)*SCL); al=tex(sm3,*side)*(1-cap[:,None])+tex(sm3,*face)*cap[:,None]
hgt=sm3.mean(2); hgt=hgt-cv2.GaussianBlur(hgt,(0,0),14); gx,gy=cv2.Sobel(hgt,cv2.CV_32F,1,0,ksize=5)/90,cv2.Sobel(hgt,cv2.CV_32F,0,1,ksize=5)/90
tang=np.cross(AX,ns); tang/=np.linalg.norm(tang,axis=-1,keepdims=True)+1e-6; bu,bv=.017,.017; n1=ns-bu*(tex(gx,*side)[:,None]*tang+tex(gy,*side)[:,None]*AX); n2=ns-bv*(tex(gx,*face)[:,None]*Bx-tex(gy,*face)[:,None]*UP); nb=n1*(1-cap[:,None])+n2*cap[:,None]; nb/=np.linalg.norm(nb,axis=-1,keepdims=True)
al=al*(1-.35)+.35*al.mean(1,keepdims=True); gm=bl(room.mean(2),1.0)-bl(room.mean(2),9); jx=np.nonzero(STN); al=al*np.array((.665,.655,.635))*(1+np.clip(gm[(jx[0]+330)%H,(jx[1]*1+610)%W]/70,-.3,.3))[:,None]*(1+np.clip((tex(cv2.GaussianBlur(stone.mean(2),(0,0),16)-stone.mean(),*side)*(1-cap)+tex(cv2.GaussianBlur(stone.mean(2),(0,0),16)-stone.mean(),*face)*cap)/110,-.2,.2))[:,None]; al=al*(1+.10*np.clip(1-np.abs(np.maximum(r,np.abs(a))-R_)/.02,0,1)*((r>R_-.03)&(np.abs(a)>R_-.03)))[:,None]
PT[STN]=ps; NM[STN]=nb; ALB=room.copy(); ALB[STN]=al
MA=cv2.resize(STN.astype(np.float32),(PW,PH),interpolation=cv2.INTER_AREA)
# ---- light
C=ctypes.CDLL("./shade.so"); fp=np.ctypeslib.ndpointer(np.float32,flags="C"); u8=np.ctypeslib.ndpointer(np.uint8,flags="C"); C.sun.argtypes=[ctypes.c_int,fp,fp,u8,fp,fp]+[ctypes.c_float]*3+[fp,ctypes.c_int,fp]; C.sun.restype=None; f3=lambda a:np.ascontiguousarray(a,dtype=np.float32)
Pf,Nf,Sf=f3(PT.reshape(-1,3)),f3(NM.reshape(-1,3)),np.ascontiguousarray(STN.ravel().astype(np.uint8)); k_=np.arange(40); gr=np.sqrt((k_+.5)/40)*.0075; ga=k_*2.399963
wb=bl(np.random.default_rng(7).normal(0,1,(H//8,W//8)),9); WOB=cv2.resize(wb/wb.std()*.06,(W,H),interpolation=cv2.INTER_CUBIC)
def direct(phi):       # phi 0: along the axis, onto the left wall. phi 90: across it, onto the right wall
    L=math.cos(phi)*eR+math.sin(phi)*eL; S=np.cross(L,UP); D=f3(L+(gr*np.cos(ga))[:,None]*S+(gr*np.sin(ga))[:,None]*UP); out=np.zeros(len(Pf),np.float32); C.sun(len(Pf),Pf,Nf,Sf,f3(CEN),f3(AX),R_,R_,.0045,D,40,out); v=out.reshape(H,W)
    o=PT-CEN; u,h=(o@S.astype(np.float32)),o[...,1]; pool=(1-sm(.30,1.75,np.sqrt((u/1.05)**2+((h+.05)/1.0)**2)+WOB))**.85; return v*pool
dl=(PT-CEN); AO=1-.0*dl[...,0]; vis=np.where(px<768,0.,1.)
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
# a painter's hand: every edge a little uneven, and one skin of brushwork over room, stone and shadow
def nz(k,a,b): z=cv2.GaussianBlur(np.random.default_rng(k).normal(0,1,(H,W)).astype(np.float32),(0,0),sigmaX=a,sigmaY=b); return z/z.std()
MXw=(xx+.75*nz(1,16,16)+.28*nz(2,4,4)).astype(np.float32); MYw=(yy+.75*nz(3,16,16)+.28*nz(4,4,4)).astype(np.float32); q1=nz(5,9,1.5); q2=nz(6,1.7,8); mxz=np.clip(nz(8,40,40)*.6+.5,0,1); IMP=np.clip(q1*mxz+q2*(1-mxz),-2.4,2.4)*.022
cache={}
def lit(phi):
    k=round(phi,7)
    if k not in cache:
        if len(cache)>6: cache.pop(next(iter(cache)))
        cache[k]=direct(phi)
    return cache[k]
NLw,NRw=NM@eR.astype(np.float32),NM@eL.astype(np.float32); WARM=np.array((1.10,.99,.80),np.float32); COOL=np.array((.90,.97,1.08),np.float32); HP=math.pi/2
cord=(np.exp(-((px-768-.3*np.sin(py/37))/1.25)**2)*(py<HZ-(CEN[1]+R_)/CEN[2]*F+4)).astype(np.float32)
r_=np.random.default_rng(4); ND=110; DU=CEN+np.stack([r_.uniform(-1.9,1.9,ND),r_.uniform(-1.1,1.1,ND),r_.uniform(-.6,1.5,ND)],1); dph=r_.uniform(0,TAU,(ND,4)); dk=r_.integers(1,3,(ND,3)); db=r_.uniform(.3,1,ND); OY,OX=np.mgrid[-3:4,-3:4].astype(np.float32)
def lights(t):         # (angle, strength): one light walks from one side to the other; then the first side lights up again
    return [(HP*key(t,[(0,0),(2.5,0),(5.0,1),(12,1)]),key(t,[(0,1),(8.9,1),(11.2,0),(12,0)])),(0.,key(t,[(0,0),(6.1,0),(7.7,1),(12,1)]))]
def frame(t):
    t=t%DUR; Ls=[(p,s) for p,s in lights(t) if s>1e-4]; E=0; bw=np.zeros((H,W),np.float32); tot=0
    for p,s in Ls:
        E=E+lit(p)*s; a,b=math.cos(p)*s,math.sin(p)*s; tot+=s; bw=bw+a*(.5+.5*np.clip(-NLw,0,1)+.0)*1.+0*b; bw=bw+b*(.5+.5*np.clip(-NRw,0,1))
    bounce=.055*bw*np.where(fl&~STN,1.15,1.)+.03*tot; amb=.27*(.80+.20*np.clip(NM[...,1],-1,1))
    img=ALB*(amb[...,None]*COOL+bounce[...,None]*np.array((1.1,1.,.82),np.float32)+(E*.96)[...,None]*WARM); img=img*(1-.9*cord[...,None])+np.array((122,104,80))*((.34+.62*tot*np.exp(-((py-HZ+430)/330).clip(-9,0)**2))*.9*cord)[...,None]
    img=cv2.remap(img.astype(np.float32),MXw,MYw,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)*(1+IMP[...,None])
    o=cv2.resize(img,(PW,PH),interpolation=cv2.INTER_AREA)
    tt=TAU*t/DUR
    for k in range(ND):
        q=DU[k]+np.array((.10*math.sin(dk[k,0]*tt+dph[k,0]),.09*math.sin(dk[k,1]*tt+dph[k,1]),.08*math.sin(dk[k,2]*tt+dph[k,2]))); X,Y=(768+F*q[0]/q[2])*K/SS,(HZ-F*q[1]/q[2])*K/SS; xi,yi=int(X),int(Y)
        if not(4<xi<PW-5 and 4<yi<PH-5): continue
        if MA[yi,xi]>.5 and q[2]>CEN[2]-.5: continue
        br=0
        for p,s in Ls:
            L=math.cos(p)*eR+math.sin(p)*eL; v=q-CEN; u=v@np.cross(L,UP); al_=v@L; ins=al_<0 and abs(v[1])<R_*1.02 and abs(u)<R_*1.05; br+=0 if ins else s*(1-float(sm(.6,1.5,math.hypot(u,v[1]))))
        br*=db[k]*(.6+.4*math.sin(3*tt+dph[k,3]))*30
        if br>.5: o[yi-3:yi+4,xi-3:xi+4]+=(np.exp(-((OX+xi-X)**2+(OY+yi-Y)**2)/.8)*br)[...,None]*WARM
    o=np.where(o>200,200+(1-np.exp(-(o-200)/45))*45,o); O=P.copy(); O[Y0:Y0+PH,X0:X0+PW]=np.interp(np.clip(o,0,255),np.arange(0,2561)/2560.*255,GAM).round().astype(np.uint8); return O
if MODE in("p","still"):
    import time; a0=time.time(); check(frame,[0,3.8,8]); print("sec",round((time.time()-a0)/4,2)); c=lambda x:frame(x)[Y0:Y0+PH,X0:X0+PW]; F_=[c(x) for x in (0,3.3,3.8,4.3,5.6,8.2)]; Image.fromarray(np.vstack([np.hstack(F_[:2]),np.hstack(F_[2:4]),np.hstack(F_[4:])])).save("z.png"); Image.fromarray(frame(8.2)).save("e.png")
if MODE=="r": run(frame,"stone.wav",OUT+".mp4",crf=6)

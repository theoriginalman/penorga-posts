import sys; sys.path[:0]=["../toolkit"]
from base import *
import numba as nb
from scipy.interpolate import PchipInterpolator as PC
# "Reverie": a whale comes up in a cup of tea, breathes out, rolls forward, lifts its tail and is gone. World in poster pixels: X right, Z to the viewer, h up from the tea.
OUT="Penorga_Reverie"; f32=np.float32; S=.74; AX,AY=-26.,632.
E_=math.radians(29.); SE,CE=math.sin(E_),math.cos(E_); CX,CY=750*S+AX,376*S+AY; RT=335*S
BASE=word_poster("Reverie","REV-uh-ree","noun",["A daydream so nice","you forget where you are."])
# ---- the cup, laid on the poster paper; the tea on its own, continued a little past its edge
raw=np.asarray(Image.open("cup_raw.png").convert("RGB"),f32); pap=np.median(np.concatenate([raw[:70].reshape(-1,3),raw[-60:].reshape(-1,3)]),0)
yy,xx=np.mgrid[0:H,0:W].astype(f32); mp=lambda A:cv2.warpAffine(A,np.array([[S,0,AX],[0,S,AY]],f32),(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)
rq=raw/pap; dist=np.abs(cv2.GaussianBlur(raw,(0,0),2)-pap).max(2); _,lab=cv2.connectedComponents((dist<9).astype(np.uint8),connectivity=4)
bg=(lab==lab[5,5]).astype(np.uint8); hol=(lab==lab[400,1200]).astype(np.uint8); far=cv2.GaussianBlur(cv2.erode(bg|hol,np.ones((9,9),np.uint8)).astype(f32),(0,0),5)[...,None]
rq=rq*(1-far)+far; CUP=np.clip(BASE*mp(rq.astype(f32)),0,255) if False else None
lay=mp(rq.astype(f32)); ins=mp((1-far[...,0]).astype(f32))[...,None]; grain=BASE/cv2.GaussianBlur(BASE,(0,0),12); flat=np.median(BASE[600:1300].reshape(-1,3),0)
art=np.clip(flat*lay,0,255)*(.55+.45*grain)          # porcelain keeps its own white
CUP=np.where(yy[...,None]<AY+90,BASE,0)+0.; CUP=BASE*(1-ins)+art*ins; CUP=np.where((yy[...,None]>620),CUP,BASE); sh=np.minimum(lay,1); CUP=CUP*(1-(1-ins))+BASE*np.where(ins<1,sh,1)*(1-ins)
tm=((raw[...,0]-raw[...,2])>74).astype(np.uint8); tm[:205]=0; tm[520:]=0; _,l,st,_=cv2.connectedComponentsWithStats(tm); tm=(l==1+np.argmax(st[1:,4])).astype(np.uint8); tm=cv2.morphologyEx(tm,cv2.MORPH_CLOSE,np.ones((41,41),np.uint8))
TM=np.clip(mp(cv2.GaussianBlur(tm.astype(f32),(0,0),1.2))*1.15-.1,0,1)
hard=(TM>.9).astype(np.uint8); ring=((cv2.dilate(hard,np.ones((61,61),np.uint8))>0)&(hard==0)).astype(np.uint8); TEA=cv2.inpaint(np.clip(CUP,0,255).astype(np.uint8),ring,5,cv2.INPAINT_TELEA).astype(f32)
# ---- whale
Q=np.load("whale_parts.npz"); pre=lambda s:np.dstack([s[...,:3]*s[...,3:]/255,s[...,3]/255]).astype(f32); BT,TT=pre(Q["B"]),pre(Q["T"]); BT[:,905:]=0
Kb,Kt=.64,.53; R=190.; HC=5.; x0,xe=int(Q["x0"]),905; top,bot=Q["top"],Q["bot"]; PHI=math.radians(22); BX,BZ=8.,-18.
U_=PC([.45,1.3,2.3,3.0,4.35,5.15,5.75,6.5,7.4],[-240,-45,118,200,425,548,600,700,880])
def u_(t): return float(U_(np.clip(t,.45,7.4)))
sx=np.linspace(x0,xe-1,130); rr=np.interp(sx,np.arange(len(top)),(bot-top)/2); yc=np.interp(sx,np.arange(len(top)),(bot+top)/2)
al=np.radians(np.array([-40,-28,-16,-4,8,20,32,44,55,65,74,82,90])); EX=np.array([6,12,18,24,30,36,42.])
lift=lambda t:17*pulse(t,1.0,2.2,2.9,4.1)-30*float(sm(4.7,5.5,t))
def body(t):
    u=u_(t); a=np.clip((u-(sx-x0)*Kb)/R,-2.4,2.4)[:,None]; w=np.concatenate([rr[:,None]*np.sin(al),rr[:,None]+EX],1); z=np.concatenate([rr[:,None]*np.cos(al),0*rr[:,None]+0*EX],1)*Kb*.95
    rad=R+w*Kb-(rr*Kb*sm(830,904,sx)**2)[:,None]*1.5; X=-rad*np.sin(a); h=HC+lift(t)-R+rad*np.cos(a); Z=z+0*X; X,Z=X*math.cos(PHI)+Z*math.sin(PHI),Z*math.cos(PHI)-X*math.sin(PHI)
    V=yc[:,None]-w; Ug=np.repeat(sx[:,None],w.shape[1],1); shd=np.ones_like(X); return X+BX,Z+BZ,h,Ug,V,shd
kt=[4.0,4.7,5.3,5.9,6.5,7.3,8.2,9.0,9.8]
BH=PC(kt,[-200,-112,-77,-68,-80,-92,-122,-245,-410]); P0=PC(kt,[48,48,46,36,19,6,1,0,0]); P1=PC(kt,[112,112,108,80,36,8,2,0,0]); GA=PC(kt,[24,26,33,48,65,77,80,80,80]); FL=PC(kt,[1.,1,1,.95,.6,.0,-.35,-.6,-.6])
tv=np.linspace(655,8,72); ta=np.linspace(4,556,71); TC=278.
def tail(t):
    t=float(np.clip(t,4.0,9.8)); p0,p1,g=(math.radians(float(k(t))) for k in (P0,P1,GA)); bh=float(BH(t)); L=(655-tv)*Kt; psi=p0+p1*np.clip(L/280,0,1.2)**1.6
    dl=np.gradient(L); d=np.cumsum(np.sin(psi)*dl); up=np.cumsum(np.cos(psi)*dl); hc=bh+up; i=int(np.argmax(hc)); d0=-d[i] if hc[i]<=0 else -np.interp(0,hc[:i+1],d[:i+1])
    a=((ta-TC)*Kt)[None]; q=(np.abs(a)/137)**2; fl=float(FL(t)); spread=sm(150,230,L)[:,None]
    lagT=-24*fl*q*spread; lagN=(26*max(fl,-.4)+10)*q*spread; a=a*(1-.05*abs(fl)*spread)
    dd=(d0+d)[:,None]+np.sin(psi)[:,None]*lagT+np.cos(psi)[:,None]*lagN; hh=(bh+up)[:,None]+np.cos(psi)[:,None]*lagT-np.sin(psi)[:,None]*lagN
    D=(math.cos(g),-math.sin(g)); Sx=(math.sin(g),math.cos(g)); bul=np.sqrt(np.clip(1-(a/ (30*1.)) **2,0,1))*25*(1-spread)
    cp,sp=np.cos(psi)[:,None],np.sin(psi)[:,None]; dd=dd-cp*bul; hh=hh+sp*bul; X=dd*D[0]+a*Sx[0]; Z=dd*D[1]+a*Sx[1]; X,Z,hh=np.broadcast_arrays(X,Z,hh)
    shd=(1.03-.16*np.sin(psi)[:,None])*np.ones_like(X); return X+BX-9-40*(1-float(sm(5.1,6.7,t))),Z+BZ+3+11*(1-float(sm(5.4,6.6,t))),hh,np.repeat(ta[None],len(tv),0),np.repeat(tv[:,None],len(ta),1),shd
OX,OY,RW,RH=170,630,720,480
def proj(X,Z,h): p=1+(Z*CE+h*SE)/2400.; return CX+X*p,CY+(Z*SE-h*CE)*p
@nb.njit(fastmath=True,cache=True)
def tri(col,hb,zb,P,T):
    n,m=P.shape[:2]; Hh,Ww=zb.shape; th,tw=T.shape[:2]
    for i in range(n-1):
        for j in range(m-1):
            for k in range(2):
                A=P[i,j]; B=P[i+1,j+1]; C=P[i+1,j] if k==0 else P[i,j+1]
                x0=min(A[0],B[0],C[0]); x1=max(A[0],B[0],C[0]); y0=min(A[1],B[1],C[1]); y1=max(A[1],B[1],C[1])
                if x1<0 or y1<0 or x0>=Ww or y0>=Hh: continue
                den=(B[1]-C[1])*(A[0]-C[0])+(C[0]-B[0])*(A[1]-C[1])
                if abs(den)<1e-6: continue
                for y in range(max(0,int(y0)),min(Hh-1,int(y1)+1)+1):
                    for x in range(max(0,int(x0)),min(Ww-1,int(x1)+1)+1):
                        a=((B[1]-C[1])*(x-C[0])+(C[0]-B[0])*(y-C[1]))/den; b=((C[1]-A[1])*(x-C[0])+(A[0]-C[0])*(y-C[1]))/den; c=1-a-b
                        if a<-1e-4 or b<-1e-4 or c<-1e-4: continue
                        z=a*A[2]+b*B[2]+c*C[2]
                        if z<=zb[y,x]: continue
                        u=a*A[4]+b*B[4]+c*C[4]; v=a*A[5]+b*B[5]+c*C[5]
                        if u<0 or v<0 or u>=tw-1 or v>=th-1: continue
                        iu=int(u); iv=int(v); fu=u-iu; fv=v-iv; s=a*A[6]+b*B[6]+c*C[6]
                        w0=(1-fu)*(1-fv); w1=fu*(1-fv); w2=(1-fu)*fv; w3=fu*fv
                        al=T[iv,iu,3]*w0+T[iv,iu+1,3]*w1+T[iv+1,iu,3]*w2+T[iv+1,iu+1,3]*w3
                        if al<.02: continue
                        if al>.5: zb[y,x]=z
                        for q in range(3): col[y,x,q]=(T[iv,iu,q]*w0+T[iv,iu+1,q]*w1+T[iv+1,iu,q]*w2+T[iv+1,iu+1,q]*w3)*s+col[y,x,q]*(1-al)
                        col[y,x,3]=al+col[y,x,3]*(1-al); hb[y,x]=a*A[3]+b*B[3]+c*C[3]
SS=2
def wv(eta,X,Z):       # wave height under a point
    n=eta.shape[0]; k=(n-1)/(2*RT); return cv2.remap(eta.astype(f32),((X+RT)*k).astype(f32),((Z+RT)*k).astype(f32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def draw(parts,eta,mirror=False):
    col=np.zeros((RH*SS,RW*SS,4),f32); hb=np.full((RH*SS,RW*SS),-999.,f32); zb=np.full((RH*SS,RW*SS),-1e9,f32)
    for (X,Z,h,U,V,s),T in parts:
        hr=h-wv(eta,X,Z)
        if hr.max()<-70: continue
        x,y=proj(X,Z,-h if mirror else h); d=Z*CE+(-h if mirror else h)*SE
        P=np.stack([(x-OX)*SS,(y-OY)*SS,d,hr,U,V,s],2).astype(f32); tri(col,hb,zb,P,T)
    return col,hb
def parts(t):
    r=[]
    if .45<t<6.6: r.append((body(t),BT))
    if 4.0<t<9.8: r.append((tail(t),TT))
    return r
down=lambda A:cv2.resize(A,(RW,RH),interpolation=cv2.INTER_AREA)
# ---- the tea as real water: a wave equation in a round cup, pushed aside by the whale and hit by the drops
NG=168; DT=1/240.; CW=165.
def foot(t):
    F=np.zeros((NG,NG),f32); k=(NG-1)/(2*RT)
    for (X,Z,h,U,V,s),T in parts(t):
        a=cv2.remap(T[...,3],U.astype(f32),V.astype(f32),cv2.INTER_LINEAR)>.5; g=(a*sm(-9,3,h)*sm(75,20,h)); m=g>.02; ix=((X+RT)*k)[m]; iz=((Z+RT)*k)[m]; o=(ix>=0)&(iz>=0)&(ix<NG-1)&(iz<NG-1)
        np.maximum.at(F,(iz[o].astype(int),ix[o].astype(int)),g[m][o].astype(f32))
    return np.minimum(1,cv2.GaussianBlur(cv2.dilate(F,np.ones((5,5),np.uint8)),(0,0),4.2))
@nb.njit(fastmath=True)
def wave(FP,IMP,nst,NG,c2,dt,mask,loops):
    e=np.zeros((NG,NG)); v=np.zeros((NG,NG)); nf=FP.shape[0]; out=np.zeros((nf,NG,NG),np.float32); L=np.zeros((NG,NG)); Lv=np.zeros((NG,NG))
    for lp in range(loops):
        for f in range(nf):
            out[f]=e; g=(f+1)%nf
            for s in range(nst):
                for i in range(1,NG-1):
                    for j in range(1,NG-1):
                        if mask[i,j]:
                            a=0.; b=0.
                            for q in range(4):
                                y=i+(1 if q==0 else -1 if q==1 else 0); x=j+(1 if q==2 else -1 if q==3 else 0)
                                if mask[y,x]: a+=e[y,x]-e[i,j]; b+=v[y,x]-v[i,j]
                            L[i,j]=a; Lv[i,j]=b
                m=0.;n=0
                for i in range(1,NG-1):
                    for j in range(1,NG-1):
                        if mask[i,j]:
                            v[i,j]+=dt*(c2*L[i,j]-1.15*v[i,j])+dt*9.*Lv[i,j]
                            e[i,j]+=dt*v[i,j]-(FP[g,i,j]-FP[f,i,j])/nst*9.+IMP[f,i,j]/nst; m+=e[i,j]; n+=1
                m/=n
                for i in range(NG):
                    for j in range(NG):
                        if mask[i,j]: e[i,j]=(e[i,j]-m*.05)
    return out
# ---- drops that run off the tail and the head
rng=np.random.default_rng(12); DR=[]
al_=TT[...,3]>.5; edge=(al_&~(cv2.erode(al_.astype(np.uint8),np.ones((5,5),np.uint8))>0)); ey,ex=np.where(edge); ok=(ey<330)&(ey>10); ok&=~al_[np.minimum(ey+7,al_.shape[0]-1),ex]; ey,ex=ey[ok],ex[ok]
def on(P,u,v,fn,t):    # world point of a texture point on the tail
    X,Z,h,U,V,s=fn(t); i=np.interp(-v,-tv,np.arange(len(tv))); j=np.interp(u,ta,np.arange(len(ta))); g=lambda A:float(cv2.remap(A.astype(f32),np.array([[j]],f32),np.array([[i]],f32),cv2.INTER_LINEAR)[0,0]); return np.array([g(X),g(Z),g(h)])
GR=560.
for n in range(1500):
    if len(DR)>=120: break
    t=5.55+3.0*rng.random()**1.7; k=rng.integers(len(ey)); p=on(None,ex[k],ey[k],tail,t); q=on(None,ex[k],ey[k],tail,t-.03)
    if p[2]<14 : continue
    vel=(p-q)/.03*.35+rng.normal(0,9,3)*np.array([1,1,.6]); vh=vel[2]; tf=(vh+math.sqrt(vh*vh+2*GR*p[2]))/GR; X,Z=p[0]+vel[0]*tf,p[1]+vel[1]*tf
    if math.hypot(X,Z)>RT-16: continue
    DR.append((t,p,vel,1.3+2.0*rng.random()**2.2,tf))
def water_states():
    FP=np.stack([foot(i/FPS) for i in range(int(DUR*FPS))]).astype(np.float64); IMP=np.zeros_like(FP); k=(NG-1)/(2*RT); gy,gx=np.mgrid[0:NG,0:NG]
    for t,p,v,r,tf in DR:
        X,Z=p[0]+v[0]*tf,p[1]+v[1]*tf; f=int((t+tf)*FPS)%360; g=np.exp(-((gx-(X+RT)*k)**2+(gy-(Z+RT)*k)**2)/2/1.5**2); IMP[f]-=g*r*1.1
    z=np.linspace(-RT,RT,NG); m=(z[None]**2+z[:,None]**2)<RT*RT; dx=2*RT/(NG-1); return wave(FP,IMP,8,NG,(CW/dx)**2,DT,m,2)
import os
if not os.path.exists("eta.npy"): np.save("eta.npy",water_states())
ETA=np.load("eta.npy")
# fill outside the disc so slopes stay calm at the wall
_z=np.linspace(-RT,RT,NG); _in=((_z[None]**2+_z[:,None]**2)<(RT-4)**2).astype(f32)
def eta_(t):
    f=(t*FPS)%360; i=int(f); a=f-i; return ETA[i]*(1-a)+ETA[(i+1)%360]*a
# ---- picture
BX0,BY0=230,572; BLOW=np.load("blow.npy").astype(f32) if os.path.exists("blow.npy") else None
sl=(slice(OY,OY+RH),slice(OX,OX+RW)); ry_,rx_=np.mgrid[OY:OY+RH,OX:OX+RW].astype(f32); wX=rx_-CX; wZ=(ry_-CY)/SE; G0=CUP[sl].astype(f32); TM_=TM[sl][...,None]; GR_=grain[sl]
rad_=np.hypot(wX,wZ)/RT; calm=.25+.75*sm(1.0,.74,rad_).astype(f32)
INKT=np.array((34,16,10),f32)
def tea(t):
    e=cv2.GaussianBlur(eta_(t),(0,0),.8); gx=cv2.Sobel(e,cv2.CV_32F,1,0,scale=1/8.)/(2*RT/(NG-1)); gz=cv2.Sobel(e,cv2.CV_32F,0,1,scale=1/8.)/(2*RT/(NG-1)); gx,gz=gx*_in,gz*_in
    k=(NG-1)/(2*RT); s=lambda A:cv2.GaussianBlur(cv2.remap(A,((wX+RT)*k),((wZ+RT)*k),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT),(0,0),.7); a,b=s(gx)*calm,s(gz)*calm
    c=cv2.remap(TEA,rx_+np.clip(a*75,-16,16),ry_+np.clip(b*46,-11,11),cv2.INTER_CUBIC); L=(-.62*a-.78*b)*2.6; up=np.clip(L,0,1)[...,None]; dn=np.clip(-L,0,1)[...,None]
    c=c*(1-.55*np.minimum(dn,.8)); up=np.minimum(up**1.15*.85,.62); c=c*(1-up)+np.array((255,226,176),f32)*up; return c,a,b
def lump(img,x,y,rx,ry,col,al):     # one drop, soft edged
    a,b,c,d=int(y-ry-2),int(y+ry+3),int(x-rx-2),int(x+rx+3)
    if a<0 or c<0 or b>=RH or d>=RW: return
    Y,X=np.mgrid[a:b,c:d]; q=np.sqrt(((X-x)/rx)**2+((Y-y)/ry)**2); m=np.clip((1-q)*min(rx,ry)+.5,0,1)*al; hl=np.exp(-(((X-x+rx*.3)/rx/.34)**2+((Y-y+ry*.35)/ry/.3)**2))*.8; k=np.array(col,f32)*(1-hl[...,None])+np.array((255,246,228),f32)*hl[...,None]; img[a:b,c:d]=img[a:b,c:d]*(1-m[...,None])+k*m[...,None]
def frame(t):
    t=t%DUR; eta=eta_(t); T,ga,gb=tea(t); P_=parts(t)
    if P_:
        col,hb=draw(P_,eta); up=hb>0
        A=down(col*up[...,None]); dep=np.exp(np.minimum(hb,0)/19.); B=down(col*((~up)*dep)[...,None])
        rc,rh=draw(P_,eta,True); far_=np.exp(-np.clip(rh,0,200)/170.); M=down(rc*((rh>0)*far_)[...,None])
        wob=lambda I,k:cv2.remap(I,(rx_-OX+np.clip(ga*k,-18,18)),(ry_-OY+np.clip(gb*k,-14,14)),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        B=wob(B,60); b=B[...,3:]*.86; T=T*(1-b)+(B[...,:3]*T/255*.75+INKT*B[...,3:]*.25)*.86           # seen through the tea
        M=cv2.GaussianBlur(wob(M,120),(0,0),1.1); m=M[...,3:]*.50; T=T*(1-m)+M[...,:3]*.50*np.array((.62,.52,.50),f32)  # mirrored on it
        # a thin bright line where the water climbs the skin
        w=down((np.exp(-((hb-.6)/1.5)**2)*(col[...,3])).astype(f32)[...,None].repeat(3,2)); 
    F_=G0*(1-TM_)+np.clip(T,0,255)*TM_
    if P_:
        c=A[...,:3]*(.93+.07*GR_); F_=F_*(1-A[...,3:])+c; F_=F_*(1-w*.42)+np.array((255,222,170),f32)*w*.42
    for t0,p,v,r,tf in DR:
        for sh_ in (0,DUR):
            q=t+sh_-t0
            if 0<=q<tf:
                h=p[2]+v[2]*q-.5*GR*q*q; x,y=proj(p[0]+v[0]*q,p[1]+v[1]*q,h); sp=abs(v[2]-GR*q)*CE; g=float(sm(0,.10,q)); lump(F_,x-OX,y-OY,r*g+.2,r*g*(1+sp/300)+.2,(176,92,30),.88)
    O=CUP.copy(); O[sl]=F_
    d=BLOW[int(round(t*FPS))%360]
    if d.max()>.004:
        d=np.clip(cv2.resize(d,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),0,None); a=np.clip(d[...,3:],0,1); lt=np.clip(d[...,:1]/np.maximum(a,.02)*1.25-.12,0,1)
        s=(slice(BY0,BY0+d.shape[0]),slice(BX0,BX0+d.shape[1])); g=grain[s]; vap=(np.array((160,182,200),f32)*(1-lt)+np.array((246,248,247),f32)*lt)*(.5+.5*g); a=a*(.78-.20*float(sm(2.8,5.,t))); O[s]=O[s]*(1-a)+vap*a
    return np.clip(O+.5,0,255).astype(np.uint8)

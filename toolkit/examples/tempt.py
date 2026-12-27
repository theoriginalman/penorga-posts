import sys; sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
# "I can resist everything except temptation.": a dignified cat, an apple, and a paw that has its own ideas
OUT="wilde-temptation-cat"; X_,Y_=64,548; PW,PH=952,635; CX,CY=66,112; CW,CH=1344,896; EDGE=631.
def page():
    im=Image.new("RGB",(W,H),(250,247,240)); d=ImageDraw.Draw(im); k=(30,29,28)
    for i,l in enumerate(["I can resist everything","except temptation."]): d.text((540,250+i*68),l,font=F("Regular",54),fill=k,anchor="ms",features=["-liga"])
    d.text((540,392),"Oscar Wilde",font=F("Regular",36),fill=k,anchor="ms",features=["-liga"])
    a=Image.open(HERE+"/logo.png").getchannel("A").point([max(0,min(255,int((i-45)*255/190))) for i in range(256)]); a=a.crop(a.getbbox()); im.paste(Image.new("RGB",a.size,k),((W-a.width)//2,1240),a); return np.asarray(im).copy()
P=page(); sl=(slice(CY,CY+CH),slice(CX,CX+CW)); PL=np.load("plate.npy")[sl].copy(); CAT=np.load("cat.npy")[sl].copy(); LEG=np.load("leg.npy"); SKIN=np.load("skin.npy"); f32=np.float32
yy,xx=np.mgrid[CY:CY+CH,CX:CX+CW].astype(f32); rng=np.random.default_rng(7)
LEGp=np.dstack([LEG[...,:3]*LEG[...,3:],LEG[...,3]]).astype(f32)
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
# ---------------------------------------------------------------- the apple: where it is
R=80.; GY=806.; REST=896.; endx=lambda y:1130+82*np.clip((y-632)/248,0,1); XE=float(endx(GY))
DT=1/600.; N=int(DUR/DT); tt=np.arange(N+1)*DT; AX=np.zeros(N+1); AY=np.zeros(N+1); AR=np.zeros(N+1); FALL=np.zeros(N+1,bool); T1=5.35; T2=6.42; T3=9.55
def nudge(t): u=t-T1; return 7.*math.exp(-u/.33)*math.sin(TAU*1.35*u) if u>0 else 0.
# pushed, it slows down and nearly stops on the brink, then tips over
vx=0.; x=REST; al=None; free=None; rot=0.
for i in range(N+1):
    t=tt[i]
    if t<T2: x=REST+nudge(t)*float(1-sm(T2-.4,T2,t)); y=GY-R; r=(x-REST)/R
    elif t<T3 or free is None:
        if al is None:
            u=t-T2; D=XE-REST-2; Tp=1.45; q=min(1,u/Tp); s=(1-(1-q)**2.5); s=s*float(sm(0,.16,u))**.5 if u<.16 else s; x=REST+D*s; y=GY-R; r=(x-REST)/R
            if u>Tp+.12: al=.03; om=.16; r0=r
        elif free is None:
            om+=46*math.sin(al)*DT; al+=om*DT; x=XE-2+R*math.sin(al)+1.4*al; y=GY-R*math.cos(al); r=r0+al
            if al>.92: free=(x,y,om*R*math.cos(al)*.9,om*R*math.sin(al)); tf=t; rf=r; print("tips",round(t,2)) if __name__=="__main__" else 0
        else: pass
        if free is not None:
            u=t-tf; x=free[0]+free[2]*u; y=free[1]+free[3]*u+.5*4200*u*u; r=rf+om*u
    if al is not None and t<T3: FALL[i]=True
    if free is not None and t<T3: u=t-tf; x=free[0]+free[2]*u; y=free[1]+free[3]*u+.5*4200*u*u; r=rf+om*u
    if t>=T3:           # the next one comes in from the left and settles in the same place
        u=(t-T3)/2.15; x0=-40.; D=REST-x0
        s=1-(1-min(1,u))**2.2; x=x0+D*s; back=t-(T3+1.93); x+=(6*math.sin(TAU*1.1*back)*math.exp(-back/.22)*float(1-sm(.3,.5,back)) if back>0 else 0); y=GY-R; r=(x-REST)/R
    AX[i],AY[i],AR[i]=x,y,r
I=lambda a,t:float(np.interp(t%DUR,tt,a))
# ---------------------------------------------------------------- the apple: how it looks
S2=2; n=int(R*1.14)*2*S2; g=(np.arange(n)+.5)/S2-n/S2/2; gx,gy=np.meshgrid(g/R,g/R); yaw,pit=math.radians(-24),math.radians(-13)
ax=np.array((math.sin(yaw)*math.cos(pit),-math.sin(pit)*1.,math.cos(yaw)*math.cos(pit))); ax/=np.linalg.norm(ax)      # x right, y down, z to us
e1=np.cross((0,1,0),ax); e1/=np.linalg.norm(e1); e2=np.cross(ax,e1)
rad=lambda ph:(1-.13*np.cos(ph)**2-.27*np.exp(-(ph/.40)**2)-.16*np.exp(-((np.pi-ph)/.34)**2))
def ins(z): q=gx[...,None]*0; ux=gx*ax[0]+gy*ax[1]+z*ax[2]; rr=np.sqrt(gx**2+gy**2+z**2); return rr-rad(np.arccos(np.clip(ux/np.maximum(rr,1e-6),-1,1)))
Zs=np.linspace(1.05,-1.05,260); hit=np.full(gx.shape,np.nan); prev=ins(np.full(gx.shape,Zs[0]))
for a,b in zip(Zs,Zs[1:]):
    c=ins(np.full(gx.shape,b)); k=np.isnan(hit)&(c<=0)&(prev>0); hit[k]=(a+(b-a)*prev/(prev-c+1e-9))[k]; prev=c
ok=~np.isnan(hit); zf=np.where(ok,hit,0.); ux,u1,u2=[gx*v[0]+gy*v[1]+zf*v[2] for v in (ax,e1,e2)]; PHI=np.arctan2(u2,u1); RHO=np.hypot(u1,u2); FR=np.arctan2(RHO,ux)
e=1e-3; g3=[]; rr0=lambda X,Y,Z:np.sqrt(X*X+Y*Y+Z*Z)-rad(np.arccos(np.clip((X*ax[0]+Y*ax[1]+Z*ax[2])/np.maximum(np.sqrt(X*X+Y*Y+Z*Z),1e-6),-1,1)))
nv=np.stack([rr0(gx+e,gy,zf)-rr0(gx-e,gy,zf),rr0(gx,gy+e,zf)-rr0(gx,gy-e,zf),rr0(gx,gy,zf+e)-rr0(gx,gy,zf-e)],2); nv/=np.maximum(np.linalg.norm(nv,axis=2,keepdims=True),1e-9)
hol=np.exp(-(FR/.42)**4); nv=nv*(1-.55*hol[...,None])+ax*(.55*hol[...,None]); nv/=np.linalg.norm(nv,axis=2,keepdims=True)
Lk=np.array((-.52,-.66,.55)); Lk/=np.linalg.norm(Lk); dif=np.clip(nv@Lk,0,1); wrap=np.clip((nv@Lk+.35)/1.35,0,1); hv=Lk+np.array((0,0,1)); hv/=np.linalg.norm(hv); sp=np.clip(nv@hv,0,1)
canv=cv2.GaussianBlur(rng.normal(0,1,gx.shape).astype(f32),(0,0),2.0); canv/=canv.std()
SH=(.10+.30*wrap**1.4+.78*dif**1.15); BN=np.clip(nv[...,1]*.8-.25,0,1)*.20*np.clip(1.3-np.abs(gx),0,1); SPEC=(.42*sp**70+.13*sp**14)*(1+.16*canv)*(1-.8*hol); FRES=np.clip(1-nv[...,2],0,1)**3*np.clip(-nv[...,0]*.8-nv[...,1]*.5,0,1)*.28
ALP=ok.astype(f32); tr=np.where(FR<np.pi/2,RHO,RHO)/max(1e-6,np.nanmax(np.where(ok,RHO,0)))*188.
def apple(rot,dim=1.):
    a=PHI-rot*1.0; T=cv2.remap(SKIN,(200+tr*np.cos(a)).astype(f32),(200+tr*np.sin(a)).astype(f32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    c=T*SH[...,None]*np.array((1.08,.93,.74))+BN[...,None]*T*np.array((1.,.75,.5))+(SPEC[...,None]*np.array((255,232,190)))+FRES[...,None]*np.array((190,150,95)); c=np.clip(c,0,255)*dim
    q=np.dstack([c*ALP[...,None],ALP]).astype(f32); return cv2.resize(q,None,fx=1/S2,fy=1/S2,interpolation=cv2.INTER_AREA)
def paste(F,q,cx,cy,mask=None):     # premultiplied patch with its middle at cx,cy
    h,w=q.shape[:2]; ix,iy=int(math.floor(cx-w/2)),int(math.floor(cy-h/2)); fx,fy=cx-w/2-ix,cy-h/2-iy; q=cv2.warpAffine(cv2.copyMakeBorder(q,0,1,0,1,cv2.BORDER_CONSTANT,value=(0,0,0,0)),np.array([[1,0,fx],[0,1,fy]],f32),(w+1,h+1)); x0,y0=ix-CX,iy-CY
    a,b,c,d=max(0,y0),min(CH,y0+h+1),max(0,x0),min(CW,x0+w+1)
    if a>=b or c>=d: return
    q=q[a-y0:b-y0,c-x0:d-x0]
    if mask is not None: q=q*mask[a:b,c:d,None]
    F[a:b,c:d]=F[a:b,c:d]*(1-q[...,3:])+q[...,:3]
TOP=np.clip(yy-EDGE,0,1)*np.clip(endx(yy)-xx,0,1)*np.clip(880-yy,0,1)          # the table top
NEAR=1-np.clip(yy-GY+4,0,1)*np.clip(np.where(yy<880,endx(yy),1212+2)-xx+.5,0,1)      # hidden by the nearer half of the table once it is over the side
def drawapple(F,t,shadow=True):
    x,y,r=I(AX,t),I(AY,t),I(AR,t); i=min(N,int(t/DT)); fl=FALL[i]
    if x<-60 or y>1130: return
    if not fl or x<XE+20:
        k=1-float(sm(XE-10,XE+22,x)); a,b=max(0,int(GY-60-CY)),min(CH,int(GY+75-CY)); c,d=max(0,int(x-120-CX)),min(CW,int(x+210-CX))
        if d>c:
            X,Y=xx[a:b,c:d]-x,yy[a:b,c:d]-GY; g=.62*np.exp(-(((X-34)/80)**2+((Y-3)/21)**2)**1.1)+.62*np.exp(-((X-4)/38)**2-((Y-1)/9)**2); g=np.clip(g,0,.93)*TOP[a:b,c:d]*k; F[a:b,c:d]*=(1-g)[...,None]
            rf=np.exp(-(((X+2)/46)**2+((Y-22)/17)**2))*TOP[a:b,c:d]*k; F[a:b,c:d]+=rf[...,None]*np.array((20,4,1),f32)
    dim=1-.62*float(sm(GY-20,1010,y)); q=apple(r,dim); paste(F,q,x,y,NEAR if fl else None)
# ---------------------------------------------------------------- the paw
LS=.50; AXV=180.
def leg(F,t):
    s=PAW(t)
    if s is None: return
    (tx,ty),(bx,by),(kx,ky),front,press=s
    u=np.linspace(0,1,90); px=(1-u)**2*bx+2*u*(1-u)*kx+u*u*tx; py=(1-u)**2*by+2*u*(1-u)*ky+u*u*ty; sg=np.hypot(np.diff(px),np.diff(py)); S=np.concatenate([[0],np.cumsum(sg)]); Ltot=S[-1]
    x0,x1=int(min(px.min(),tx)-70),int(px.max()+75); y0,y1=int(py.min()-75),int(py.max()+75); x0,y0=max(CX,x0),max(CY,y0); x1,y1=min(CX+CW,x1),min(CY+CH,y1); Y,X=np.mgrid[y0:y1,x0:x1].astype(f32)
    best=np.full(X.shape,1e9,f32); us=np.zeros_like(X); vs=np.zeros_like(X)
    for i in range(89):
        dx,dy=px[i+1]-px[i],py[i+1]-py[i]; l=sg[i]+1e-6; w=((X-px[i])*dx+(Y-py[i])*dy)/(l*l); w_=np.clip(w,0,1) if i<88 else np.maximum(w,0); w_=w_ if i else np.minimum(w,1) if 88>0 else w_
        ex,ey=X-px[i]-w_*dx,Y-py[i]-w_*dy; d=ex*ex+ey*ey; k=d<best; best=np.where(k,d,best); us=np.where(k,S[i]+w_*l,us); vs=np.where(k,(dx*(Y-py[i])-dy*(X-px[i]))/l,vs)
    fr=(Ltot-us)/LS; kf=max(0.,500/max(60.,Ltot/LS-120)-1); fr=fr+kf*np.maximum(0,fr-120)          # distance back from the tip, shorter where the leg points at us
    q=cv2.remap(LEGp,(1006-fr).astype(f32),(AXV+vs/LS).astype(f32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); cl=1-(1-front)*np.clip(Y-EDGE+.5,0,1)      # behind the table until it has been lifted over
    root=sm(0,38,us); q=q*(cl*root)[...,None]
    # shadow on the wood
    a=cv2.warpAffine(q[...,3],np.array([[1,0,9],[0,1,15]],f32),(q.shape[1],q.shape[0])); a=np.maximum(cv2.GaussianBlur(a,(0,0),9)*.62,cv2.GaussianBlur(cv2.warpAffine(q[...,3],np.array([[1,0,3],[0,1,6]],f32),(q.shape[1],q.shape[0])),(0,0),3)*.55); w=(slice(y0-CY,y1-CY),slice(x0-CX,x1-CX)); lift=float(sm(-45,60,ty-EDGE)); F[w]*=(1-a*TOP[w]*lift)[...,None]
    q[...,:3]*=(1-.22*sm(-10,46,vs))[...,None]; F[w]=F[w]*(1-q[...,3:])+q[...,:3]
def PAW(t):
    if t<3.45 or t>9.5: return None
    V=lambda x,y:np.array((x,y),np.float64); pk=lambda ks:np.array([key(t,[(a,b[m]) for a,b in ks]) for m in (0,1)]); ax_=REST-R+4
    # up behind the table, out to the side, over the edge, down on the wood, and along it
    tip=pk([(3.45,(668,720)),(3.95,(676,588)),(4.4,(796,580)),(4.8,(776,706)),(4.98,(776,706)),(5.32,(ax_,750)),(6.12,(ax_,750)),(6.27,(ax_-17,745)),(T2,(ax_,750)),(7.5,(952,760)),(8.55,(780,706)),(8.95,(790,582)),(9.25,(676,600)),(9.5,(668,740))])
    if T2<=t<7.5: q_=min(t,6.66); tip=V(I(AX,q_)-R+4+(27*(1-math.exp(-(t-6.66)/.075)) if t>6.66 else 0),750+10*float(sm(T2,6.8,t)))
    if 7.5<=t<8.55: tip[0]+=(I(AX,6.66)-R+31-952)*float(1-sm(7.5,8.2,t))
    base=pk([(3.45,(655,860)),(3.95,(652,790)),(4.4,(606,590)),(4.8,(604,592)),(8.55,(604,592)),(8.95,(606,590)),(9.25,(652,790)),(9.5,(655,860))])
    fr=1. if 4.4<=t<=8.95 else 0.; m=(tip+base)/2; bow=-(20*pulse(t,4.35,4.8,8.55,9.0)+5); return tip,base,m+V(4,bow*2),fr,0.
# ---------------------------------------------------------------- the cat
EYE=[(395.,345.4,23.,22.6),(520.8,346.4,22.6,21.6)]
GX=[(0,8),(.35,8),(.55,0),(1.55,0),(1.72,8),(2.7,8),(3.0,-9),(5.36,-9),(5.52,-9),(5.72,0),(6.08,0),(6.26,8),(8.3,8.6),(9.05,8.6),(9.25,0),(9.9,0),(10.08,-9),(10.35,-9),(11.55,8),(12,8)]
GY_=[(0,4.5),(.35,4.5),(.55,0),(1.55,0),(1.72,4.5),(2.7,4.5),(3.0,-3.5),(5.52,-3.5),(5.72,0),(6.08,0),(6.26,4.5),(8.1,4.5),(8.5,8),(9.05,8),(9.25,0),(9.9,0),(10.08,4.5),(12,4.5)]
def lid(t):
    b=.0
    for a,s in ((.45,.07),(2.84,.07),(5.62,.05),(9.14,.06)): b=max(b,math.exp(-((t-a)/s)**4))
    return max(b,.99*pulse(t,.95,1.2,1.28,1.5),.24*pulse(t,2.95,3.2,5.2,5.36),.97*pulse(t,9.42,9.62,9.68,9.86),.13)
def dil(t): return key(t,[(0,.62),(.4,.6),(.7,.35),(1.6,.35),(2.4,1.),(2.75,.95),(3.3,.4),(5.36,.4),(5.42,.9),(5.9,.6),(6.4,1.),(8.6,1.),(9.4,.4),(10.0,.4),(11.6,.62),(12,.62)])
irn=cv2.GaussianBlur(rng.normal(0,1,(64,64)).astype(f32),(0,0),1.1); irn/=irn.std()
# lids made of the cat's own fur: the eyes are painted over from around, with hairs borrowed from the forehead
_full=np.clip(CAT[...,:3],0,255).astype(np.uint8); _m=np.zeros(_full.shape[:2],np.uint8)
for x,y,rx,ry in EYE: cv2.ellipse(_m,(int(x-CX),int(y-CY)),(int(rx+9),int(ry+8)),0,0,360,255,-1)
LIDT=cv2.GaussianBlur(cv2.inpaint(_full,_m,7,cv2.INPAINT_TELEA).astype(f32),(0,0),5); LID=[]
for j,(x,y,rx,ry) in enumerate(EYE):
    b=LIDT[int(y-34)-CY:int(y+34)-CY,int(x-36)-CX:int(x+36)-CX]; h=CAT[205-CY+22:273-CY+22,(400 if j==0 else 440)-CX:(472 if j==0 else 512)-CX,:3]; d=np.clip(h/np.maximum(cv2.GaussianBlur(h,(0,0),7),4),.4,2.2); d=cv2.warpAffine(d,cv2.getRotationMatrix2D((36,34),(-28 if j==0 else 28),1.25),(72,68),borderMode=cv2.BORDER_REFLECT); LID.append((b*.55+np.array((40,30,21.))*.56)*(1+(d-1)*.8))
def eyes(C,t):
    gx_,gy_=key(t,GX),key(t,GY_); L=lid(t); D=dil(t)
    for j,(x,y,rx,ry) in enumerate(EYE):
        s=(slice(int(y-34)-CY,int(y+34)-CY),slice(int(x-36)-CX,int(x+36)-CX)); X,Y=xx[s]-x,yy[s]-y; e=np.sqrt((X/rx)**2+(Y/ry)**2); op=1-sm(.945,1.03,e)
        ix,iy=X-gx_*.62,Y-gy_*.62; d=np.hypot(ix/22.5,iy/22.5); an=np.arctan2(iy,ix)
        n=cv2.remap(irn,((an+np.pi)*9.5%63).astype(f32),(np.clip(d,0,1)*24+20*j).astype(f32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        go,gr=np.array((196,146,52.)),np.array((118,122,66.)); k=sm(.55,.92,d)[...,None]; c=gr*(1-k)+go*k; c=c*(1+.08*n[...,None])
        lit=.50+.62*np.clip((X*.42+Y*.75)/22+.35,0,1.15)-(.12 if j else 0)*(X<0)*np.clip(-X/20,0,1); c=c*lit[...,None]; c=c*(1-.75*sm(.93,1.06,d)[...,None])
        w=6.4+7.2*D; hgt=15.5+2.2*D; px_,py_=X-gx_,Y-gy_+1; pq=np.abs(px_)/w; py2=np.abs(py_)/hgt; pd=pq**(1.7+.3*D)+py2**(1.7+.3*D); pu=(1-sm(.88,1.12,pd))[...,None]; c=c*(1-pu)+np.array((9,9,8.))*pu
        hx,hy=X+9.5-gx_*.12+(2 if j else 0),Y+8.; hl=(1-sm(.6,1.15,np.hypot(hx/4.6,hy/4.6)))[...,None]*.92; c=c*(1-hl)+np.array((236,232,214.))*hl
        c*=(1-.55*sm(-ry*.45,-ry*.98,Y))[...,None]
        ed=-ry-1.5+(2*ry-3)*L-(X/rx)**2*(9*L**3)+(X*(.10 if j==0 else -.10))*L**2          # the lid's edge, a gentle arc when shut
        fur=LID[j]*(1+.28*np.exp(-((Y-ed+8)/6.)**2)*min(1,L*1.4))[...,None]; shut=float(sm(.72,.98,L)); half=float(sm(.02,.5,L))
        sh=np.exp(-np.clip(Y-ed,0,None)/5)*.5; c=c*(1-sh*(L>.02))[...,None]
        cur=C[s][...,:3]*(1-op[...,None])+np.clip(c,0,255)*op[...,None]
        a=(1-sm(-1.,1.,Y-ed))*((1-sm(.95,1.04,e))*(1-half)+(1-sm(1.0,1.36,e))*half); a=np.maximum(a,shut*(1-sm(1.0,1.32,e))); cur=cur*(1-a[...,None])+fur*a[...,None]
        ln=np.exp(-((Y-ed)/(1.3+.3*shut))**2)*(1-sm(.80,1.02,np.abs(X)/rx))*min(1,L*5)*.85; cur=cur*(1-ln[...,None])+np.array((8,6,5.))*ln[...,None]
        C[s][...,:3]=cur
def cat(F,t):
    C=CAT.copy(); eyes(C,t); p=TAU*t/DUR
    dx=key(t,[(0,5),(.4,5),(.8,0),(1.6,0),(2.3,12),(2.7,12),(3.25,-13),(5.36,-13),(5.8,0),(6.05,0),(6.8,17),(8.2,24),(8.95,24),(9.4,0),(9.95,-1),(10.3,-10),(11.6,5),(12,5)])
    yaw_=key(t,[(0,4),(.35,4),(.75,0),(1.6,0),(2.2,8),(2.7,8),(3.15,-15),(5.36,-15),(5.8,0),(6.08,0),(6.6,10),(8.9,13),(9.35,0),(9.95,0),(10.25,-11),(11.55,4),(12,4)])
    pit_=key(t,[(0,2),(.35,2),(.75,-1),(1.6,-1),(2.2,5),(2.7,5),(3.15,-9),(5.36,-9),(5.8,0),(6.08,0),(6.6,4),(8.0,5),(8.5,9),(9.05,9),(9.4,-1),(9.95,0),(10.3,3),(12,2)])
    dy=key(t,[(0,2),(.8,0),(1.6,0),(2.3,7),(2.7,7),(3.2,-5),(5.36,-5),(5.44,2),(5.8,1),(6.1,0),(7.0,-3),(7.9,-8),(8.45,-15),(8.95,-13),(9.5,0),(10.3,3),(12,2)])+1.2*math.sin(4*p)
    roll=math.radians(key(t,[(0,1),(.8,0),(1.6,0),(2.3,3.5),(2.7,3.5),(3.2,-3.),(5.36,-3.),(5.8,0),(6.1,0),(7.1,4),(8.4,6),(8.95,5),(9.4,0),(10.3,-1.5),(11.6,1),(12,1)]))
    ear=pulse(t,5.36,5.42,5.7,6.1)*.8+pulse(t,8.60,8.64,8.72,9.0)+.45*pulse(t,3.1,3.4,5.1,5.36); perk=pulse(t,1.7,2.1,2.6,2.9)+pulse(t,6.2,6.6,8.5,8.6)
    X,Y=xx,yy; w=1-sm(430,628,Y); wb=1-sm(520,630,Y)
    u=X-dx*w; v=Y-dy*w; qx,qy=460.,470.; a=roll*w; ex,ey=u-qx,v-qy; u=qx+ex*np.cos(a)+ey*np.sin(a); v=qy-ex*np.sin(a)+ey*np.cos(a)
    # a small turn of the head: the nose travels further than the ears
    dep=np.exp(-((u-458)/92)**2-((v-405)/88)**2)*1.0+.35*np.exp(-((u-458)/150)**2-((v-345)/110)**2)-.35*np.exp(-((v-190)/60)**2)*np.exp(-((u-455)/190)**4); u=u-yaw_*dep; v=v-pit_*dep
    for sx in (-1,1):   # ears
        cx_=455+sx*118; ew=(1-sm(170,262,v))*np.exp(-((u-cx_)/72)**4); u=u-sx*(9*ear-4*perk)*ew; v=v-(13*ear-5*perk)*ew
    br=.5-.5*math.cos(4*p); u=u-(u-460)*.012*br*np.exp(-((v-585)/60)**2)
    q=CAT_P(C); q=cv2.remap(q,(u-CX).astype(f32),(v-CY).astype(f32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); a=np.clip(q[...,3:],0,1); m=np.clip(EDGE-Y+.5,0,1)[...,None]; return F*(1-a*m)+np.clip(q[...,:3],0,255)*m
def CAT_P(C): C[...,:3]*=C[...,3:]; return C
def scene(t,fast=1):
    F=PL.copy(); F=cat(F,t)
    if t>T2:
        v=math.hypot(I(AX,min(t+.01,11.999))-I(AX,max(0,t-.01)),I(AY,min(t+.01,11.999))-I(AY,max(0,t-.01)))/.02/FPS
        if v>9:
            n=min(9,int(v/5)+1); G=np.zeros_like(F)
            for k in range(n): H_=F.copy(); drawapple(H_,min(11.999,t+(k/n-.25)*.5/FPS)); G+=H_
            F=G/n
        else: drawapple(F,t)
    else: drawapple(F,t)
    leg(F,t); return F
def frame(t):
    t=t%DUR; O=P.copy(); O[Y_:Y_+PH,X_:X_+PW]=np.clip(cv2.resize(255*(np.clip(scene(t),0,255)/255)**.86,(PW,PH),interpolation=cv2.INTER_AREA)+.5,0,255).astype(np.uint8); return O
if __name__=="__main__":
    if sys.argv[1]=="p":
        T=[float(x) for x in sys.argv[2:]]; ims=[cv2.resize(frame(x)[548:1183,64:1016],(714,476),interpolation=cv2.INTER_AREA) for x in T]; Image.fromarray(np.vstack([np.hstack(ims[i:i+3]) for i in range(0,len(ims)//3*3,3)])).save("z.png")
    elif sys.argv[1]=="f": Image.fromarray(frame(float(sys.argv[2]))).save("still.png")

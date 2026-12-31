import sys; sys.path[:0]=["../toolkit"]
from base import *
import ctypes
MODE=sys.argv[1] if len(sys.argv)>1 else ""
OUT="Penorga_Best_Fighter"; X0,Y0,PW,PH=64,548,952,635; G=.84; W,H=1428,952; S=W/1536.   # work at 1.5x the picture, S: painting to work pixels
P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); calm=np.asarray(Image.open("calm_raw.png").convert("RGB")).astype(np.float32); storm=np.asarray(Image.open("rock_raw.png").convert("RGB")).astype(np.float32)
bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s); GAM=255*(np.arange(0,2561)/2560.)**G; fl=lambda a:np.ascontiguousarray(a,dtype=np.float32)
HZ=551; Yr,Xr=np.mgrid[0:1024,0:1536].astype(np.float32)
# ---- the rock, cut out of the calm painting
gc=calm.mean(2); reg=np.zeros((1024,1536),np.uint8); cv2.fillPoly(reg,[np.array([(888,642),(900,540),(908,480),(925,420),(945,390),(975,370),(1000,368),(1030,378),(1070,415),(1100,480),(1118,520),(1135,560),(1150,642)],np.int32)],1)
OL=[(894,637),(896,612),(898,592),(900,572),(906,543),(911,512),(913,486),(918,452),(927,425),(938,405),(955,388),(973,377),(991,374),(1009,377),(1026,386),(1041,397),(1056,411),(1070,430),(1082,451),(1092,475),(1100,497),(1108,516),(1117,532),(1126,556),(1133,583),(1138,610),(1142,637)]
rk4=np.zeros((4096,6144),np.uint8); cv2.fillPoly(rk4,[np.array(OL,np.int32)*4],255); rk=(cv2.resize(rk4,(1536,1024),interpolation=cv2.INTER_AREA)/255.).astype(np.float32); edge=bl(np.random.default_rng(2).normal(0,1,rk.shape),2.2); edge/=edge.std(); rk=np.clip((bl(rk,1.6)-.5+.09*edge)*2.6+.5,0,1)*(Yr<637)*(cv2.dilate(rk4[::4,::4],np.ones((9,9)))>0)
x0,x1,y0,y1=884,1156,362,634; RC=calm[y0:y1,x0:x1]; RA=bl(rk[y0:y1,x0:x1],.5); foot=36; RC=np.concatenate([RC,RC[::-1][:foot]*.55]); RA=np.concatenate([RA,np.repeat(RA[-4:-3],foot,0)]); k_=1.23*S; rw,rh=int(RC.shape[1]*k_),int(RC.shape[0]*k_); er=cv2.erode((RA>.5).astype(np.uint8),np.ones((9,9))).astype(np.float32); inpc=np.where(er[...,None]>.5,RC,bl(RC*er[...,None],4)/np.maximum(bl(er,4),1e-3)[...,None]*(.92+.10*edge[:RA.shape[0],:RA.shape[1],None])); ROCK=fl(np.dstack([cv2.resize(inpc,(rw,rh),interpolation=cv2.INTER_CUBIC).clip(0,255),cv2.resize(RA,(rw,rh),interpolation=cv2.INTER_CUBIC).clip(0,1)]))
rx0=int(945*S-rw/2); base=int(640*S); ry0=int(base-(634-362)*k_)
# ---- skies: one calm, one stormy, same horizon
def heal(im,m,src,s1=30):
    q=8; sm8=cv2.resize(im,(192,128),interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8); m8=(cv2.resize(m,(192,128),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8); m8=cv2.dilate(m8,np.ones((3,3))); m8[int(HO/8)-1:]=0; f=cv2.inpaint(sm8,m8,3,cv2.INPAINT_TELEA).astype(np.float32); low=cv2.resize(cv2.GaussianBlur(f,(0,0),s1/q),(1536,1024),interpolation=cv2.INTER_CUBIC); w=np.clip(1-m,0,1)[...,None]; return im*w+src*(1-w)
xi=np.arange(1536); MI=lambda im,c:im[:,np.clip(2*c-xi,0,1535)]
hole=bl(cv2.dilate((rk>.02).astype(np.uint8),np.ones((13,13))),3); HO=626; cs=heal(calm,hole,MI(calm,1152))
cs=cv2.remap(cs,np.where(Xr<945,14+Xr*(1004/945.),1018+(Xr-945)*(480/591.))[:HZ].astype(np.float32),((Yr-HZ)/.865+626)[:HZ].astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
sp=np.zeros((1024,1536),np.float32); cv2.fillPoly(sp,[np.array([(524,600),(528,300),(600,190),(700,150),(860,150),(960,200),(1030,300),(1110,430),(1140,600)],np.int32)],1.); sp=np.clip(bl(sp,20)*1.25-.02,0,1); HO=551; wy=sm(385,455,Yr)[...,None]; wx=sm(960,1010,Xr)[...,None]; ssk=heal(storm,sp,(np.roll(storm,405,1)*(1-wy)+MI(storm,522)*wy)*(1-wx)+MI(storm,1150)*wx)[:HZ]; _=0
rs=lambda a:cv2.resize(a,(W,int(HZ*S)),interpolation=cv2.INTER_AREA).astype(np.float32); SKC,SKS=rs(cs),rs(ssk); HY=SKC.shape[0]; band=np.clip((np.arange(HY)/HY-.82)/.18,0,1)[:,None,None]; SKS=SKS*(1-.0*band)
FO=1300*S; CAM=6.1; D=FO*CAM/((640-HZ)*S); XC=768*S; w2x=lambda px,z=D:(px-XC)/FO*z; RL,RR=w2x(rx0+16),w2x(rx0+rw-14); RCX,RCZ,RAD=(RL+RR)/2,D+7,(RR-RL)/2
RP=fl([w2x(rx0),CAM-(ry0-HY)/FO*D,rw/FO*D,rh/FO*D])
# ---- noise that repeats
SZ=512
def tile(sx,sy,k): z=np.random.default_rng(k).normal(0,1,(SZ,SZ)); f=np.exp(-2*(np.pi**2)*((np.fft.fftfreq(SZ)[None]*sx)**2+(np.fft.fftfreq(SZ)[:,None]*sy)**2)); z=np.fft.ifft2(np.fft.fft2(z)*f).real; return z/z.std()
a_,b_=tile(16,16,1),tile(7,7,2); lace=1-np.minimum(np.abs(a_)*.9,1.)*.62-np.minimum(np.abs(b_)*.8,1)*.38; lace=np.argsort(np.argsort(lace.ravel())).reshape(SZ,SZ)/SZ**2.; NA=fl(lace); NB=fl(.75*tile(26,3.6,3)+.45*tile(9,1.7,4)); NV=fl(np.argsort(np.argsort((.6*tile(3.2,60,5)+.5*tile(1.6,26,6)).ravel())).reshape(SZ,SZ)/SZ**2.)
# ---- grid and waves (whole numbers of cycles in 12 s, true deep-water speed)
NC,NR=960,560; zz=np.concatenate([np.geomspace(7,170,NR-70),np.geomspace(173,2600,70)]); uu=np.linspace(-1.0,1.02,NC); GX=fl((uu[None]*zz[:,None]).ravel()); GZ=fl(np.repeat(zz[:,None],NC,1).ravel()); GDZ=fl(np.repeat(np.maximum(np.gradient(zz),.75*np.gradient(uu)[0]*zz)[:,None],NC,1).ravel())
r=np.random.default_rng(23); WV=[]; TI=6.15; IX,IZ=RL-1.0,D+1
for n_,tot,cnt,spr in [(2,1.15,2,.12),(3,1.25,3,.22),(4,.62,4,.40),(5,.52,5,.55),(6,.32,6,.7),(8,.22,7,.85),(10,.15,8,1.),(13,.10,8,1.1),(17,.065,9,1.2),(22,.040,9,1.3),(29,.024,8,1.4),(38,.013,6,1.5)]:
    om=TAU*n_/DUR; k=om*om/9.81
    for j in range(cnt):
        th=-.30+spr*((j+.5)/cnt*2-1)*1.0+r.normal(0,.06); kx,kz=k*math.cos(th),k*math.sin(th); ph0=(kx*IX+kz*IZ-om*TI) if n_<=5 else r.uniform(0,TAU); WV.append((kx,kz,om,ph0,tot/cnt**.62 if n_>5 else tot/cnt*1.18,k,n_))
KX,KZ,OM,PHS,AM,KK,NN=[np.array(c,np.float32) for c in zip(*WV)]; CALM=np.where(NN>=5,.0,.02)+np.where(NN>=8,.16,0)+np.where((NN>=5)&(NN<8),.05,0); LAG=(38-NN)/36*.7
def E(t,lag=0.): return float(sm(1.0+lag,4.7+lag*.6,t)*(1-sm(7.6+lag*.8,10.9+lag*.9,t)))
C_=ctypes.CDLL("./ocean.so"); fp=np.ctypeslib.ndpointer(np.float32,flags="C"); I_=ctypes.c_int; C_.waves.argtypes=[I_,fp,fp,fp,I_]+[fp]*11; C_.shade.argtypes=[I_]*4+[fp]*7+[fp,I_,I_,fp,I_,I_,fp,fp,fp,I_,fp,fp]; C_.splat.argtypes=[I_]+[fp]*7+[I_,I_]
for f_ in (C_.waves,C_.shade,C_.splat): f_.restype=None
HITS=[(3.75,.36),(6.15,1.0),(8.62,.46)]
def hitenv(t): return sum(p*float(sm(h-.55,h+.12,t)*(1-sm(h+.15,h+1.5,t))) for h,p in HITS)
dl=np.hypot((GX-(RL-.5))/4.5,(GZ-(D+1))/7.); dr_=np.hypot(GX-RCX,(GZ-RCZ)*.9)-RAD; BUMP=np.exp(-dl**2); COL=np.exp(-np.clip(dr_,0,99)/2.6)
def surf(t):
    env=np.array([E(t,l) for l in LAG]); am=fl(AM*(CALM+(1-CALM)*env)); X,Y,Z,J=(np.zeros(len(GX),np.float32) for _ in range(4)); C_.waves(len(GX),GX,GZ,GDZ,len(KX),fl(KX),fl(KZ),fl((OM*t+PHS)%TAU),am,fl(KK),fl(np.where(NN<=10,1.0,.8)),fl(BUMP*3.0*hitenv(t)),X,Y,Z,J); return X,Y,Z,J
def foam():
    if os.path.exists("rfoam.npy") and os.path.getmtime("rfoam.npy")>os.path.getmtime("rock.py"): return np.load("rfoam.npy",mmap_mode="r")
    f=np.zeros(len(GX),np.float32); o=np.zeros((360,len(GX)),np.uint8); dt=1/FPS
    for i in range(-40,360):
        t=(i/FPS)%DUR; X,Y,Z,J=surf(t); e=E(t,.2); br=np.clip((.62-J)/.45,0,1)*np.clip((Y+.2)/1.2,0,1); h=hitenv(t); near=COL*(.55*e+.75*h)*(1+.5*np.clip((RCX-GX)/9,-.6,1)); f=np.maximum(f*math.exp(-dt/1.9),np.maximum(br*.98,np.clip(near,0,1.05))*min(1,.15+e*1.3)); 
        if i>=0: g=float(1-sm(10.0,11.8,t)) if t>9 else 1.; o[i]=np.clip(f*g*200,0,255)
    np.save("rfoam.npy",o); return o
# ---- spray: every burst is thousands of drops thrown up the rock, falling back under gravity
def burst(h,p,k):
    r=np.random.default_rng(k); nj=int(60+110*p); n=int(230000*p**1.1)+9000; j=r.integers(0,nj,n); ja=r.beta(1.15,1.5,nj); u=r.random(nj)
    vy=(6.+22.*p**.62*(.35+.65*r.random(nj)**1.3))*(1-.78*ja**1.1); vx=-(12.5*ja**.9*p**.45)+r.normal(1.0,1.0,nj); vz=r.normal(-1.0,2.6,nj); wash=r.random(nj)<.20; vx=np.where(wash,r.uniform(1.5,7.5,nj)*p**.4,vx); vz=np.where(wash,-r.uniform(1.5,5,nj),vz); vy=np.where(wash,vy*.62,vy); t0=h-.16+r.exponential(.09,nj)+.10*u; xx0=RL-.2-3.2*u*ja*2; zz0=D-1+7*r.random(nj)
    s=r.beta(1.25,1.35,n); sp=.18+.9*r.random(n)**2.5; return dict(t0=t0[j]+r.random(n)*.55*p+.02,x=xx0[j]+r.normal(0,.55,n),y=r.normal(.6+1.4*p,.6,n),z=zz0[j]+r.normal(0,.6,n),vx=vx[j]*(.30+.85*s)+r.normal(0,1,n)*sp*.75,vy=vy[j]*(.22+.84*s)+r.normal(0,1,n)*sp*.75,vz=vz[j]*.7+r.normal(0,1,n)*sp*.6,k=.08+.6*r.random(n)**3,r=.018+.050*r.random(n)**4,m=.5+r.random(n),b=np.clip(r.normal(.62,.34,nj)[j]+.16*r.normal(0,1,n),.08,1.25))
BU=[burst(h,p,60+i) for i,(h,p) in enumerate(HITS)]
def puffs(h,p,k):
    r=np.random.default_rng(k); n=int(520*p)+60; ja=r.beta(1.4,2.4,n); return dict(t0=h+r.random(n)*.5,x=RL-.4-3*ja*r.random(n),y=r.uniform(.3,2,n),z=D+r.uniform(-1,6,n),vx=-(9*ja*p**.5)+r.normal(1,1.2,n),vy=(4+17*p**.6*r.random(n)**1.0)*(1-.7*ja),vz=r.normal(0,1.5,n),k=1.0+.8*r.random(n),r=.5+1.1*r.random(n),m=.6+.8*r.random(n))
PU=[puffs(h,p,80+i) for i,(h,p) in enumerate(HITS)]
def fly(b,t,g=9.81,wind=2.2,up=0.):
    a=t-b["t0"]; ok=(a>0)&(a<5); q={k:v[ok] for k,v in b.items()}; a=a[ok]; k=q["k"]; e=np.exp(-k*a); vt=-g/k*(1-up); x=q["x"]+wind*a+(q["vx"]-wind)*(1-e)/k; y=q["y"]+vt*a+(q["vy"]-vt)*(1-e)/k; z=q["z"]+q["vz"]*(1-e)/k; return x,y,z,wind+(q["vx"]-wind)*e,vt+(q["vy"]-vt)*e,a,q
def spray(t,water,dep):
    f=np.zeros((H,W),np.float32); fr=f.copy(); fb=f.copy(); fw=f.copy(); m1=np.zeros((H//4,W//4),np.float32)
    for b in BU:
        x,y,z,vx,vy,a,q=fly(b,t); 
        if not len(x): continue
        px=XC+FO*x/z; py=HY-FO*(y-CAM)/z; c=np.clip(px.astype(int),0,W-1); alive=(y>-.8)&(px>-20)&(px<W+20)&(py>-20); ry_=np.clip(py.astype(int),0,H-1); seen=(dep[ry_,c]>z-1.5)|(dep[ry_,c]>1e8); alive&=seen; R=np.maximum(.50,q["r"]*(1+.15*a)*FO/z); m=q["m"]*np.minimum(1,(q["r"]*FO/z/.5)**2)*np.clip(a/.05,0,1)*(1-.38*sm(.8,1.6,a))*(1-sm(1.5,2.6,a))*1.0*np.clip((y+.8)/1.6,0,1); front=z<RCZ-np.sqrt(np.maximum(RAD**2-(x-RCX)**2,0))*1.0-0; inside=np.abs(x-RCX)<RAD
        for buf,sel,mm in ((f,alive&(front|~inside),m),(fb,alive&(front|~inside),m*q['b']*np.exp(-np.clip(z-D+2,0,12)*.33)),(fw,alive&(front|~inside),m*np.exp(-np.clip(z-D+2,0,12)*.33)),(fr,alive&inside&~front,m)):
            if sel.any(): C_.splat(int(sel.sum()),fl(px[sel]),fl(py[sel]),fl((vx*FO/z/FPS*.55)[sel]),fl((-vy*FO/z/FPS*.55)[sel]),fl(R[sel]),fl(mm[sel]),buf,W,H)
    for b in PU:
        x,y,z,vx,vy,a,q=fly(b,t,wind=2.8,up=.72)
        if not len(x): continue
        px=XC+FO*x/z; py=HY-FO*(y-CAM)/z; R=q["r"]*(1+1.3*a)*FO/z/4; m=q["m"]*.20*np.clip(a/.15,0,1)*np.exp(-a/1.15)*(q["r"]*FO/z/4/np.maximum(R,1e-3))**1.2; C_.splat(len(x),fl(px/4),fl(py/4),fl(vx*0),fl(vx*0),fl(R),fl(m),m1,W//4,H//4)
    return f,fb,fw,fr,cv2.resize(m1,(W,H),interpolation=cv2.INTER_CUBIC).clip(0)
gz_=calm.mean(2)[700:1000,40:800]; weave=gz_-bl(gz_,2.2); weave=weave/weave.std(); weave=np.tile(np.concatenate([np.concatenate([weave,weave[:,::-1]],1)]*1),(5,2))[:H,:W]; weave=np.clip(weave,-2.5,2.5)
ys,xs=np.mgrid[0:H,0:W].astype(np.float32); vk=(ys-ry0)/rh; uk=(xs-rx0)/rw
FO_=foam() if MODE else None
def frame(t):
    t=t%DUR; e=E(t); tt=TAU*t/DUR; dark=float(sm(.3,4.4,t)*(1-sm(7.6,11.7,t)))
    sky=0; low=np.clip(1-(np.arange(HY)/HY)**3,0,1)[:,None]
    for k in (0,.5):
        ph=(t/DUR+k)%1; mx=(xs[:HY]-(ph-.5)*34*low).astype(np.float32); w=.5-.5*math.cos(TAU*ph); a=cv2.remap(SKC,mx,ys[:HY],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT); b=cv2.remap(SKS,mx,ys[:HY],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT); sky=sky+w*(a*(1-dark)+b*dark)
    sb=cv2.resize(sky,(238,92),interpolation=cv2.INTER_AREA); sb=cv2.GaussianBlur(sb,(0,0),4)
    X,Y,Z,J=surf(t); fi=FO_[int(round(t*FPS))%360].astype(np.float32)/200; water=np.zeros((H,W,3),np.float32); dep=np.zeros((H,W),np.float32)
    C_.shade(W,H,NC,NR,GX,GZ,X,Y,Z,fl(fi),fl([FO,XC,HY,CAM,e,D,t,0.]),fl(sb),238,92,fl(ROCK*np.array((.55,.55,.55,1))),rw,rh,RP,NA,NB,SZ,water,dep)
    img=np.zeros((H,W,3),np.float32); img[:HY]=sky; img[HY:]=np.array((60,72,70)); has=dep<1e8; 
    top=np.where(has,1,0); wl=np.argmax(has&(dep>D-6)&(dep<D+3),axis=0).astype(np.float32); wl=np.where(wl>0,wl,base); wl=cv2.GaussianBlur(wl[None],(0,0),2)[0]
    far=has&(dep>=D+RAD*.35); img[far]=water[far]
    # rock: stands still; only wet, streaming water moves on it
    al=np.zeros((H,W),np.float32); rc=np.zeros((H,W,3),np.float32); al[ry0:ry0+rh,rx0:rx0+rw]=ROCK[...,3]; rc[ry0:ry0+rh,rx0:rx0+rw]=ROCK[...,:3]
    f,fb,fw,fr,mist=spray(t,wl,dep); bk=(1-np.exp(-1.0*fr))[...,None]; img=img*(1-bk)+np.array((176,184,186))*bk
    wet=0; st_=0
    for h,p in HITS:
        a=t-h-.55
        if a>-.05:
            reach=np.clip((1.06-vk)*1.0/(.25+.85*p),0,1.2); side=np.clip(1.0-uk*(1.55-.45*p)-.30*(1-vk),0,1); on=float(sm(-.05,.5,a)); wet=np.maximum(wet,(side>0)*(reach<1.02)*on*math.exp(-max(a-.6,0)/2.6)*p**.5*np.clip(side*2.4,0,1)); front=np.clip((vk-(.98-.95*p)*1.0-(a-.35)*.42)/.12+1,0,1); st_=np.maximum(st_,np.clip(side*1.7,0,1)*front*np.clip((vk-(1-.98*p)+.05)/.12,0,1)*float(sm(.05,.5,a))*math.exp(-max(a-.5,0)/1.15)*p**.6)
    if np.ndim(st_):
        v=((ys-ry0)/S/1.23-((t*150)))/300.; u=((xs-rx0)/S/1.23+10*np.sin(vk*5+uk*4)+6*vk*np.sign(uk-.45)*8*np.abs(uk-.45))/215.; q=cv2.remap(np.pad(NV,((0,1),(0,1)),mode="wrap"),((u%1)*SZ).astype(np.float32),((v%1)*SZ).astype(np.float32),cv2.INTER_LINEAR); brk=cv2.remap(np.pad(NA,((0,1),(0,1)),mode='wrap'),(((u*2.1)%1)*SZ).astype(np.float32),((v*1.7)%1*SZ).astype(np.float32),cv2.INTER_LINEAR); s_=np.clip((q-(1.0-.17*st_))/.05,0,1)*np.clip(st_*2,0,1)*np.clip((brk-.30)/.30,.12,1); rc=rc*(1-.38*wet[...,None]); rc=rc*(1-.62*s_[...,None])+np.array((150,162,166))*(.62*s_)[...,None]
    rc=rc*(1-.36*dark); fogr=np.clip((vk-.90)/.1,0,1)*.0; a=al[...,None]*(1-0); img=img*(1-a)+rc*a
    nr=has&~far; img[nr]=water[nr]
    # spray, lit from the pale side of the sky
    ds=bl(f,2.0); d5=bl(f,11); bb=(.7*bl(fb,.9)+.3*bl(fb,3))/(.7*bl(fw,.9)+.3*bl(fw,3)+.01); q_=np.log1p(bl(f,3.2)); lam=np.clip((-.6*cv2.Sobel(q_,cv2.CV_32F,1,0,ksize=5)-.0+.8*cv2.Sobel(q_,cv2.CV_32F,0,1,ksize=5))/42,-.35,.40); dens=1-np.exp(-(.62*f+.16*ds)); shade=.40+.66*bb*(.70+.30*np.exp(-d5*.35))+.40*lam
    ma=(1-np.exp(-.85*mist))[...,None]*.62; img=img*(1-ma)+np.array((142,150,152))*ma; img=img*(1-dens[...,None])+np.array((224,229,227))*(np.clip(shade,.40,1.06)*dens)[...,None]
    wv=(weave*(1-.6*al))[...,None]; img=img*(1+.026*wv)+.6*wv; img=np.where(img>205,205+(1-np.exp(-(img-205)/40))*42,img)
    o=P.copy(); v=cv2.resize(img,(PW,PH),interpolation=cv2.INTER_AREA); o[Y0:Y0+PH,X0:X0+PW]=np.interp(np.clip(v,0,255),np.arange(0,2561)/2560.*255,GAM).round().astype(np.uint8); return o
if MODE=="p":
    import time; a0=time.time(); c=lambda x:frame(x)[Y0:Y0+PH,X0:X0+PW]; Tm=[0,2.4,3.9,5.2,6.0,6.4,6.9,7.6,8.9,9.8,10.8,11.6]; F_=[c(x) for x in Tm]; print('bottom',F_[0][-4:,::200].mean(2).round()); print("sec/frame",(time.time()-a0)/12); Image.fromarray(np.vstack([np.hstack([cv2.resize(f,(620,414),interpolation=cv2.INTER_AREA) for f in F_[i:i+3]]) for i in range(0,12,3)])).save("z.png"); Image.fromarray(np.vstack([F_[0],F_[6]])).save("e.png")
if MODE=="r": run(frame,"rock.wav",OUT+".mp4",crf=6)
if MODE=="s":
    Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[Y0+140:Y0+440,X0+330:X0+700],None,fx=1.7,fy=1.7,interpolation=cv2.INTER_CUBIC) for x in g]) for g in ((6.3,6.6,7.0),(7.5,8.1,9.0))])).save("e.png")

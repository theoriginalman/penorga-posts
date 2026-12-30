import sys; sys.path[:0]=["../toolkit"]
from base import *
import ctypes, os
OUT="Penorga_Badly_Directed_Mind_Fortress"; P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); X0,Y0_,PW,PH=64,548,952,635; CR=(140,120,1460,1000); K=952/1320.
raw=np.asarray(Image.open("fortress_raw.png").convert("RGB")).astype(np.float32); LUTG=lambda a:255*(np.clip(a,0,255)/255)**.80
dsp=lambda a:cv2.resize(a[CR[1]:CR[3],CR[0]:CR[2]],(PW,PH),interpolation=cv2.INTER_AREA)
yy,xx=np.mgrid[0:1024,0:1536].astype(np.float32); bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s)
# ---- the walls against the sky
SK=[(415,600),(420,575),(432,500),(455,496),(478,493),(480,438),(497,434),(516,436),(553,431),(556,398),(590,392),(622,383),(645,389),(672,398),(673,411),(700,411),(760,409),(803,408),(804,391),(820,388),(822,381),(840,380),(890,387),(894,415),(940,421),(1000,429),(1016,431),(1016,420),(1058,409),(1085,417),(1110,423),(1111,461),(1140,468),(1160,466),(1180,470),(1192,570),(1260,600)]
wall=np.zeros((1024,1536),np.uint8); cv2.fillPoly(wall,[np.array(SK,np.int32)],1); wall[596:]=1
org=raw[...,0]-raw[...,2]; band=cv2.dilate(wall,np.ones((9,9)))-cv2.erode(wall,np.ones((9,9))); reg=((xx>674)&(xx<803)&(yy<418))|((xx>896)&(xx<1015)&(yy<433)); br=(bl(org,.6)>70)
wall[(band>0)&reg&br&(yy<np.where(xx<803,413,421+(xx-940)*.1))]=0; WA=bl(wall,.8)
# ---- the same painting before the fire
def patch(sh,flip=False):
    o=raw[:, ::-1] if flip else np.roll(raw,sh,1); return o
A=patch(470); B=np.roll(np.roll(raw,930,1),-22,0); B[-30:]=raw[-30:]; w=sm(935,990,xx)[...,None]; sky=A*(1-w)+B*w
lo=bl(raw,45); target=bl(np.where((xx<660)[...,None],raw,0),70)/np.maximum(bl((xx<660).astype(np.float32),70),1e-3)[...,None]
cut=np.zeros((1024,1536),np.uint8); cv2.fillPoly(cut,[np.array([(600,440),(600,384),(612,330),(700,270),(770,150),(1010,0),(1536,0),(1536,300),(1300,345),(1130,415),(1110,470),(1000,470)],np.int32)],1); cm=bl(cut,16)[...,None]
warm=np.clip((org+4)/26,0,1)*(yy<470)*(xx>600)*(xx<1200); cm=np.maximum(cm,bl(warm,7)[...,None]*1.3).clip(0,1)
COLD=raw*(1-cm)+sky*cm
# walls: take the orange light off them
g=raw.mean(2,keepdims=True); hot=np.clip((org-np.where(yy<445,3,14))/np.where(yy<445,20,40),0,1); hot=np.clip(bl(hot,1.8)*2.6,0,1)[...,None]*(yy<505)[...,None]; dark=np.clip(g*.50,0,46)*np.array((.72,.88,1.08)); wcold=raw*(1-hot)+dark*hot; cg=wcold.mean(2,keepdims=True)*np.array((.86,.96,1.16)); dz=(.80*sm(500,430,yy)+.12)[...,None]; wcold=wcold*(1-dz)+cg*dz; wcold*=1-.16*sm(520,400,yy)[...,None]
FULLc=COLD*(1-WA[...,None])+wcold*WA[...,None]; Cw=dsp(FULLc); Hw=dsp(raw*WA[...,None]+COLD*(1-WA[...,None])); WAd=dsp(WA)[...,None]
# windows and the lit stones, each with its own moment
lit=((org>62)&(wall>0)&(yy>405)&(yy<505)).astype(np.uint8); n,lab,st,cen=cv2.connectedComponentsWithStats(cv2.dilate(lit,np.ones((3,3))))
WIN=[(577,440,1.05),(537,466,1.9),(513,468,2.35),(648,428,2.75),(860,440,1.55),(701,431,3.0),(740,430,3.2),(779,430,2.55),(955,456,2.2),(1010,463,2.9),(1090,471,3.3),(1129,489,3.65),(1151,493,3.9)]
cx=np.stack([np.hypot((xx-a)*1.0,(yy-b)*.62) for a,b,_ in WIN],-1); own=cx.argmin(-1); dmin=cx.min(-1); wm=[]
for i in range(len(WIN)):
    m=((own==i)&(dmin<26)).astype(np.float32)*(wall>0); wm.append(dsp(bl(m,1.4))[...,None])
rest=np.clip(1-sum(wm),0,1)
# ---- fire
Q=1.5; GW,GH=int(PW/Q)+1,238; OYs=-40.; TOP=(np.array([(x-CR[0])*K for x in (672,803,896,1015)])/Q); L=ctypes.CDLL("./flame.so"); fp=np.ctypeslib.ndpointer(np.float32,flags="C"); cf=ctypes.c_float
L.step.argtypes=[fp]*9+[ctypes.c_int]*2+[cf]*5; L.step.restype=None
gy=lambda y:int(((y-CR[1])*K-OYs)/Q)
def simulate():
    if os.path.exists("fire.npz") and os.path.getmtime("fire.npz")>max(os.path.getmtime("fortress.py"),os.path.getmtime("flame.so")): z=np.load("fire.npz"); return z["T"],z["S"],z["E"]
    r=np.random.default_rng(4); z=lambda:np.zeros((GH,GW),np.float32); u,v,T,S,Pp=z(),z(),z(),z(),z(); X=np.arange(GW,dtype=np.float32); Y=np.arange(GH,dtype=np.float32)[:,None]; yb=gy(418); wind=np.ascontiguousarray((.35+1.75*np.clip((yb-np.arange(GH))/yb,0,1)**.8).astype(np.float32)); fx=np.zeros((GH,GW),np.float32)+.012
    n=int(15*FPS); TT=np.zeros((n,GH,GW),np.uint8); SS=np.zeros((n,GH,GW),np.uint8); spots=[(TOP[0]+8,9,.55,4.1),(TOP[0]+26,11,.7,3.8),(TOP[0]+44,12,.95,3.4),(TOP[0]+57,10,1.0,3.6),(TOP[1]+14,13,.95,4.0),(TOP[1]+36,10,.8,4.5),(TOP[2]+10,10,.72,4.4),(TOP[2]+28,9,.55,4.8),(TOP[2]+44,8,.42,5.2)]
    ph=r.uniform(0,6.28,(len(spots),5)); fr=r.uniform(.9,4.8,(len(spots),5)); sp=[]; E=[]; u+=wind[:,None]
    for i in range(n):
        for sub in range(2):
            t=(i+sub/2)/FPS; s=np.zeros(GW,np.float32); allE=float(sm(3.3,6.0,t)*(1-sm(8.7,10.7,t)))
            for k,(cx_,wd,am,ts) in enumerate(spots):
                e=float(sm(ts,ts+1.7,t)*(1-sm(8.6+.18*k,10.2+.10*k,t))); fl=.80+.32*np.sin(TAU*fr[k]*t+ph[k]).mean()*1.9; ww=wd*(.5+.95*e); s=np.maximum(s,e*am*fl*np.exp(-((X-cx_-1.6*math.sin(TAU*fr[k,0]*.5*t+ph[k,1]))/ww)**2))
            rough=np.interp(X,np.arange(0,GW+8,4),r.uniform(.55,1.25,len(np.arange(0,GW+8,4)))).astype(np.float32); prof=np.clip(1-np.abs(Y-yb-1)/4.,0,1); sT=np.ascontiguousarray((prof*np.clip(s*rough*1.25,0,1.15)).astype(np.float32)); sS=np.ascontiguousarray((prof*s*rough*.34+.050*np.clip(T,0,1)*(T<.55)*(T>.04)).astype(np.float32))
            L.step(u,v,T,S,Pp,sT,sS,wind,fx,GW,GH,1.,.105,.36,.0148+.030*float(sm(8.9,10.0,t)),.0030+.020*float(sm(9.6,11.6,t)))
        TT[i]=np.clip(T*200,0,255); SS[i]=np.clip(S*45,0,255); E.append(allE)
    print("speed",np.abs(v).max(),"T",T.max(),"smoke at 12s",SS[360].max(),"13.5",SS[405].max()); np.savez("fire.npz",T=TT,S=SS,E=np.array(E)); return TT,SS,np.array(E)
TT,SS,EE=simulate(); N=int(DUR*FPS)
def field(A,t):
    i=t*FPS%N; a=int(i); f=i-a; g=lambda k:A[k%N].astype(np.float32)+(A[k%N+N].astype(np.float32) if k%N+N<len(A) else 0); o=g(a) if f<1e-3 else g(a)*(1-f)+g(a+1)*f; return o
# canvas: the paint's own ridges stay where they are, and break up the edges of fire and smoke
lum=dsp(sky).mean(2); ridge=lum-bl(lum,5); ridge/=ridge.std(); rx=bl(ridge,1.3); rx/=rx.std(); ry=bl(np.roll(ridge,37,1),1.3); ry/=ry.std(); yd,xd=np.mgrid[0:PH,0:PW].astype(np.float32); HF=int((gy(470))*Q+OYs); ridge=np.clip(ridge,-2.2,2.6)
MX=((xd+1.9*rx)/Q)[:HF].astype(np.float32); MY=((yd+1.9*ry-OYs)/Q)[:HF].astype(np.float32)
pal=np.array([(0,0,0),(58,12,4),(150,36,8),(222,74,14),(248,126,26),(255,186,62),(255,232,150)],np.float32); px=np.array([0,.10,.24,.42,.62,.84,1.1])
def ramp(T): return np.stack([np.interp(T,px,pal[:,c]) for c in range(3)],2).astype(np.float32)
fk=lambda t,k:.80+.20*(.5*math.sin(TAU*(17+k%5)*t/DUR+k)+.3*math.sin(TAU*(31+k%7)*t/DUR+2*k)+.2*math.sin(TAU*(47+k%3)*t/DUR+3*k))
gnd=dsp(raw).mean(2); snow=np.clip((gnd-38)/60,0,1)*sm(330,400,yd); near=np.exp(-((xd-440)/330)**2)*np.exp(-((yd-335)/150).clip(0)**2)
# frost blown low over the ground, always to the right
r=np.random.default_rng(9); big=r.normal(0,1,(PH,PW*2)).astype(np.float32); big=np.concatenate([big]*3,1); big=cv2.GaussianBlur(big,(0,0),sigmaX=46,sigmaY=3.2)[:,PW*2:PW*4]; big/=big.std(); big2=np.concatenate([r.normal(0,1,(PH,PW*2)).astype(np.float32)]*3,1); big2=cv2.GaussianBlur(big2,(0,0),sigmaX=20,sigmaY=1.7)[:,PW*2:PW*4]; big2/=big2.std(); gm=sm(385,470,yd)*(.55+.45*sm(400,600,yd))
def roll(a,d): d%=a.shape[1]; i=int(d); f=d-i; g=lambda k:np.roll(a,k,1)[:,:PW]; return g(i)*(1-f)+g(i+1)*f
# sparks
SP=[]; rs=np.random.default_rng(21)
for k in range(95): SP.append((rs.uniform(4.3,9.0),rs.choice([(700-140)*K,(770-140)*K,(790-140)*K,(850-140)*K,(920-140)*K])+rs.normal(0,16),rs.uniform(1.0,2.3),rs.uniform(55,120),rs.uniform(34,95),rs.uniform(0,6.28),rs.uniform(.7,1.5)))
def frame(t):
    t=t%DUR; T=field(TT,t)/200.; S=field(SS,t)/45.; hot=float(np.interp(t*FPS,np.arange(len(EE)),EE)); mean=float(np.clip(T.sum()/1500.,0,1.25)); glow=hot*(.80+.20*mean)
    img=Cw.copy()
    for i,(a,b,ts) in enumerate(WIN):
        off=9.3+.13*((i*5)%13); e=float(sm(ts,ts+.75,t)*(1-sm(off,off+.85,t)))*fk(t,i); 
        if e>0: img+=(Hw-Cw)*wm[i]*min(e*1.08,1.1)
    img+=(Hw-Cw)*rest*WAd*glow*fk(t,20)
    Td=cv2.remap(T,MX,MY,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0); Sd=cv2.remap(S,MX,MY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).clip(0)
    small=cv2.resize(T,(GW//4,GH//4),interpolation=cv2.INTER_AREA); wide=cv2.resize(cv2.GaussianBlur(small,(0,0),7),(GW,GH)); wide=cv2.remap(wide,MX,MY,cv2.INTER_LINEAR); close=cv2.remap(cv2.resize(cv2.GaussianBlur(small,(0,0),2.2),(GW,GH)),MX,MY,cv2.INTER_LINEAR)
    sky_=img[:HF]; rg=ridge[:HF]; rd=1+.10*rg; Sm=cv2.GaussianBlur(Sd,(0,0),2.2); S3=cv2.GaussianBlur(Sd,(0,0),7); Sq=np.log1p(1.6*(.55*Sm+.45*Sd))
    g1=np.log1p(2*Sm); g2=np.log1p(2*S3); lam=np.zeros_like(Sm)
    for G_,k in ((g1,5.),(g2,11.)): lam+=k*(cv2.Sobel(G_,cv2.CV_32F,1,0,ksize=3)*.55-cv2.Sobel(G_,cv2.CV_32F,0,1,ksize=3)*.85)/8
    det=np.clip((g1-g2)*1.3,-.6,.8); lam=np.clip(lam+.30*det+.10*rg,-.8,1.6)[...,None]; up=np.clip(lam,0,2); a=(1-np.exp(-1.35*Sq*(1+.16*rg)))[...,None].clip(0,1)*.93
    lit_=np.clip(close*1.5+wide*1.5,0,1.25)[...,None]; smoke=np.array((23,20,22))*(1+.45*np.clip(lam,-1,0))+np.array((38,30,28))*up+lit_*(np.array((52,19,6))+np.array((150,60,18))*up); smoke=smoke*(1+.16*rg[...,None])
    out=sky_+np.array((46,17,5))*wide[...,None]*2.2; out=out*(1-a)+smoke*a; f=ramp(Td*(1+.07*ridge[:HF])); fa=np.clip(Td*3.2,0,1)[...,None]; out=out*(1-fa*.85)+f*fa*rd[...,None]+f*.12
    W_=WAd[:HF]; out=np.maximum(out,0); img[:HF]=out*(1-W_)+sky_*W_
    for t0,x,life,up,wd,ph_,sz in SP:
        q=((t-t0)%DUR)/life
        if q<1:
            X=x+wd*(q**1.4)*life+5*math.sin(ph_+q*9); Y=212-up*q*life*(1-.22*q)+3*math.sin(ph_*2+q*13); b=(1-q)**1.2*min(1,q*9)*(.65+.35*math.sin(ph_+q*40))
            xi,yi=int(X),int(Y)
            if 2<xi<PW-3 and 2<yi<HF-3 and WAd[yi,xi,0]<.3:
                oy,ox=np.mgrid[-2:3,-2:3]; k=np.exp(-((ox-(X-xi))**2+(oy-(Y-yi))**2)/(.55*sz))[...,None]*b; img[yi-2:yi+3,xi-2:xi+3]+=np.array((255,132,40))*k
    # firelight on the frost, and the frost itself moving
    img+=(np.array((58,24,6))*(snow*near*glow*fk(t,24))[...,None])
    fr=np.clip(roll(big,2*PW*t/DUR)*.55+roll(big2,4*PW*t/DUR)*.45-.35,0,2.2)*gm; img+=np.array((13,16,20))*fr[...,None]*(.75+.25*0)
    o=P.copy(); o[Y0_:Y0_+PH,X0:X0+PW]=np.clip(LUTG(img)+.5,0,255).astype(np.uint8); return o
if __name__=="__main__":
    if sys.argv[1]=="p":
        import time; a0=time.time(); check(frame,[0,3,7]); print("4 frames",round(time.time()-a0,1)); c=lambda x:frame(x)[548:1183,64:1016]; Tm=[0,1.9,3.4,4.4,5.4,6.6,7.8,9.2,9.9,10.6,11.3,11.9]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(c(x),(620,414),interpolation=cv2.INTER_AREA) for x in Tm[i:i+3]]) for i in range(0,12,3)])).save("z.png"); Image.fromarray(np.vstack([c(0),c(7.0)])).save("e.png")
    else: run(frame,"fortress.wav",OUT+".mp4",crf=5)

import sys; sys.path.insert(0,"../toolkit")
from base import *
P=np.asarray(Image.open("Penorga_If_I_Loved_You_Less.png").convert("RGB"),np.float32).copy()
X0,Y0,PW,PH=64,548,952,635; A=P[Y0:Y0+PH,X0:X0+PW].copy(); yy,xx=np.mgrid[0:PH,0:PW].astype(np.float32)
# take one painted letter off the floor (ours will lie there) by borrowing bare boards next to it
cx,cy=390-X0,1108-Y0; m=np.exp(-(np.abs((xx-cx)/33)**6+np.abs((yy-cy)/31)**6))[...,None]; A=A*(1-m)+np.roll(A,-86,1)*m
# ---- lamp
gl=np.exp(-(((xx-(767-X0))/300)**2+((yy-(745-Y0))/270)**2)); sh=np.exp(-(((xx-(767-X0))/48)**4+((yy-(694-Y0))/40)**4)); GLOW=np.clip(gl*.75+sh*.35,0,1)[...,None]
def lamp(t):
    p=TAU*t/DUR; f=.028*math.sin(5*p+.6)+.020*math.sin(11*p+2)+.014*math.sin(19*p+1)
    return f-.17*(pulse(t,5.55,5.63,5.68,5.8)+.6*pulse(t,5.86,5.92,5.96,6.12))-.10*pulse(t,11.0,11.08,11.12,11.3)
# ---- the crumpled letter, a real 3D ball
rng=np.random.default_rng(8)
def ico(n):
    g=(1+5**.5)/2; v=[(-1,g,0),(1,g,0),(-1,-g,0),(1,-g,0),(0,-1,g),(0,1,g),(0,-1,-g),(0,1,-g),(g,0,-1),(g,0,1),(-g,0,-1),(-g,0,1)]
    f=[(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),(3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
    v=[np.array(q)/np.linalg.norm(q) for q in v]; c={}
    def mid(a,b):
        k=(min(a,b),max(a,b))
        if k not in c: q=v[a]+v[b]; v.append(q/np.linalg.norm(q)); c[k]=len(v)-1
        return c[k]
    for _ in range(n): f=[t for a,b,d in f for x,y,z in [(mid(a,b),mid(b,d),mid(d,a))] for t in ((a,x,z),(b,y,x),(d,z,y),(x,y,z))]
    return np.array(v),np.array(f)
V,F0=ico(1); V=V+rng.normal(0,.20,V.shape); V/=np.linalg.norm(V,axis=1)[:,None]
r=np.where(np.arange(len(V))%5<2,rng.uniform(1.06,1.26,len(V)),rng.uniform(.68,.98,len(V))); V=V*r[:,None]*np.array([1.06,.94,1.])
v=[*V]; f=[tuple(q) for q in F0]; base=list(range(len(f)))
for lv in range(2):           # small extra creases inside each fold
    c={}; nf=[]; nb=[]
    def mid(a,b):
        k=(min(a,b),max(a,b))
        if k not in c: v.append((v[a]+v[b])/2+rng.normal(0,.050/(lv+1),3)); c[k]=len(v)-1
        return c[k]
    for (a_,b_,d_),g_ in zip(f,base):
        x,y,z=mid(a_,b_),mid(b_,d_),mid(d_,a_); nf+=[(a_,x,z),(b_,y,x),(d_,z,y),(x,y,z)]; nb+=[g_]*4
    f,base=nf,nb
VB=np.array(v); FC=np.array(f); BB=np.array(base); own={}
for i,q in enumerate(FC):
    for j in range(3): own.setdefault(tuple(sorted((q[j],q[(j+1)%3]))),[]).append((i,j))
ED=np.zeros(len(FC),int)
for o in own.values():
    if len(o)==2 and BB[o[0][0]]!=BB[o[1][0]]: ED[o[0][0]]=o[0][1]+1
rr=np.linalg.norm(VB,axis=1); dent=np.clip((rr[FC].mean(1)-.62)/.6,0,1); tint=rng.normal(0,.07,len(F0))[np.array(base)]+rng.normal(0,.03,len(FC)); LD=np.array([.60,.66,.45]); LD/=np.linalg.norm(LD)
def rot(ax,a):
    n=np.linalg.norm(ax); 
    if n<1e-9 or abs(a)<1e-9: return np.eye(3)
    x,y,z=np.array(ax)/n; K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]); return np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K@K
S=3
def ball(F,x,y,rad,R):
    n=int(rad*1.5); ix,iy=int(round(x)),int(round(y)); q=VB@R.T; t=q[FC]; nm=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); nm/=np.linalg.norm(nm,axis=1)[:,None]+1e-9
    l=np.clip(nm@LD,0,1); s=(.58+.52*l**.8)*(.62+.46*dent)*(.92+.14*np.clip(t[:,:,1].mean(1)+.2,-1,1))+tint; vis=np.where(nm[:,2]>-.05)[0]; vis=vis[np.argsort(t[vis,:,2].mean(1))]
    im=np.zeros((2*n*S,2*n*S,4),np.uint8); sc=rad*S; pts=np.stack([(t[...,0]*rad+x-ix+n)*S,(-t[...,1]*rad+y-iy+n)*S],-1)
    for i in vis:
        k=float(np.clip(s[i],.12,1.15)); w_=float(np.clip((k-.35)/.7,0,1)); col=(np.array((158,152,138))*(1-w_)+np.array((206,190,158))*w_)*min(1,k*1.04)
        cv2.fillConvexPoly(im,np.round(pts[i]*16).astype(np.int32),(*[float(z) for z in col],255.),cv2.LINE_8,4)
        if ED[i] and s[i]>.55: q_=pts[i][[ED[i]-1,ED[i]%3]]; h_=min(1.,k*1.1); cv2.line(im,*[tuple(int(z*16) for z in o) for o in q_],(218*h_,198*h_,158*h_,255.),1,cv2.LINE_AA,4)
    im=cv2.resize(im,(2*n,2*n),interpolation=cv2.INTER_AREA).astype(np.float32); al=im[...,3:]/255; rgb=im[...,:3]/np.maximum(al,1e-3)
    x0,y0=ix-n-X0,iy-n-Y0; a0,b0,a1,b1=max(0,x0),max(0,y0),min(PW,x0+2*n),min(PH,y0+2*n)
    if a1<=a0 or b1<=b0: return
    o=(slice(b0-y0,b1-y0),slice(a0-x0,a1-x0)); rgb=rgb[o]*GR[b0:b1,a0:a1]; F[b0:b1,a0:a1]=F[b0:b1,a0:a1]*(1-al[o])+rgb*al[o]
gn=cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),1.); GR=(1+.055*gn/gn.std())[...,None]       # the canvas keeps still under it
RAD=lambda yf:21.5+(yf-1100)*.055
REST=(400.,1122.)       # where a letter touches the floor when it stops
def path(k,t):          # floor x, floor y, height : k=(start,first landing,start height,arc,shift)
    t0,t1,h0,up,L1=k; a=t1; b=a+.34; c_=b+.20
    L2=(348.,1099.); L3=(366.,1107.)
    if t<t1:
        f=(t-t0)/(t1-t0); return 20+(L1[0]-20)*f,1050+(L1[1]-1050)*f,h0*(1-f)+up*4*f*(1-f)
    if t<b: f=(t-a)/.34; return L1[0]+(L2[0]-L1[0])*f,L1[1]+(L2[1]-L1[1])*f,30*4*f*(1-f)
    if t<c_: f=(t-b)/.20; return L2[0]+(L3[0]-L2[0])*f,L2[1]+(L3[1]-L2[1])*f,6*4*f*(1-f)
    u=t-c_; f=1-math.exp(-u/.22); f=min(1,f/(1-math.exp(-1.6/.22))); wob=3.0*math.exp(-u/.35)*math.sin(7.5*u)*min(1,u/.3)*float(1-sm(1.2,1.6,u)); return L3[0]+(REST[0]-L3[0])*f+wob,L3[1]+(REST[1]-L3[1])*f+wob*.4,0.
def leave(u,bend):      # knocked on, rolls out of the bottom of the picture
    s=150*(1-math.exp(-u/1.15))/(1-math.exp(-2.6/1.15))*1.12; f=s/150; return REST[0]+bend*(1-(1-min(f,1.2)/1.2)**2),REST[1]+142*f**1.12,0.
TH=[(1.70,2.62,150,120,(268.,1078.)),(7.35,8.35,90,215,(282.,1082.))]; HIT=[k[1]+.54 for k in TH]; BEND=[78,58]
def spin(fn,ts,back):
    R=[np.eye(3)]; seq=ts[::-1] if back else ts
    for a,b in zip(seq,seq[1:]):
        p,q=fn(a),fn(b); vx,vz=q[0]-p[0],(q[1]-p[1])*1.9; R.append(rot((vz,0,-vx),math.hypot(vx,vz)/23)@R[-1])
    return R[::-1] if back else R
def table(fn,t0,t1,back):
    ts=list(np.linspace(t0,t1,int((t1-t0)*120)+1)); return ts,spin(fn,ts,back)
TI=[table(lambda t,k=k:path(k,t),k[0],k[1]+.54+1.6,True) for k in TH]; TO=[table(lambda u,b=b:leave(u,b),0,3.0,False) for b in BEND]
def look(tb,t): ts,R=tb; return R[int(np.clip(round((t-ts[0])*120),0,len(ts)-1))]
def balls(t):
    out=[]; resting=True
    for i,k in enumerate(TH):
        end=HIT[i]+1.6
        if k[0]<=t<end:
            out.append((path(k,t),look(TI[i],t))); resting=resting and t<HIT[i]
        u=t-HIT[i]
        if 0<=u<3.0: out.append((leave(u,BEND[i]),look(TO[i],u)))
    if resting: out.append(((*REST,0.),np.eye(3)))
    return sorted(out,key=lambda q:q[0][1])
# ---- the blank page on the desk
CR=lambda x,y:np.array(((x-236)*952/1300,(y-157)*635/867),np.float32)
QB=[CR(1032,429),CR(1097,432),CR(1060,461),CR(983,457)]      # back left, back right, front right, front left
s_,t_=np.meshgrid(np.linspace(0,1,520),np.linspace(0,1,300)); quad=lambda s,t:(QB[0]*((1-s)*(1-t))[...,None]+QB[1]*(s*(1-t))[...,None]+QB[2]*(s*t)[...,None]+QB[3]*((1-s)*t)[...,None])
G=quad(s_,t_).astype(np.float32); TEX=cv2.remap(A.astype(np.float32),G[...,0],G[...,1],cv2.INTER_LINEAR)
pm=np.zeros((PH,PW),np.uint8); cv2.fillConvexPoly(pm,np.round(np.array(QB)).astype(np.int32),255); pm=cv2.dilate(pm,np.ones((5,5),np.uint8)); pm=np.maximum(pm,np.roll(pm,-4,1)); DESK=cv2.inpaint(np.clip(A,0,255).astype(np.uint8),pm,5,cv2.INPAINT_TELEA).astype(np.float32); DESK+= (cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),1.)*14)[...,None]*(pm[...,None]/255.)
bx=(slice(165,240),slice(515,650))
def lift(t):
    a=0
    for t0,A_ in ((2.35,1.),(4.55,.45),(8.15,.8),(9.9,.5)):
        u=t-t0
        if 0<u<2.0: a+=A_*float(sm(0,.32,u))*(1-float(sm(.6,1.95,u)))*(1+.30*math.sin(13*u)*math.exp(-u/.8))
    return a
def page(F,t):
    a=lift(t)
    if a<.012: return
    d=np.clip(((1-s_)*.62+t_*.75-.42)/.95,0,1); h=a*23*d**1.7; sh=1-.0*d; slope=np.clip(a*1.5*d**.7,0,1); shade=(1-.24*slope)[...,None]
    y0,x0=bx[0].start,bx[1].start; h_,w_=75,135; K=4; im=np.zeros((h_*K,w_*K,4),np.float32); px=((G[...,0]+h*.22-x0)*K).astype(int); py=((G[...,1]-h-y0)*K).astype(int); o=np.argsort(t_.ravel(),kind="stable"); ok=(px.ravel()[o]>=0)&(px.ravel()[o]<w_*K)&(py.ravel()[o]>=0)&(py.ravel()[o]<h_*K); o=o[ok]
    c=TEX*shade; im[py.ravel()[o],px.ravel()[o],:3]=c.reshape(-1,3)[o]; im[py.ravel()[o],px.ravel()[o],3]=1; im=np.dstack([cv2.dilate(im[...,:3],np.ones((3,3),np.uint8)),cv2.morphologyEx(im[...,3],cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))]); im[...,:3]*=im[...,3:]; im=cv2.resize(im,(w_,h_),interpolation=cv2.INTER_AREA)
    k=float(sm(.012,.06,a)); D=DESK[bx].copy(); sm_=cv2.GaussianBlur((pm[bx]/255.).astype(np.float32),(0,0),2.5); D*=(1-.26*sm_)[...,None]; q=D*(1-im[...,3:])+im[...,:3]; mk=(cv2.GaussianBlur(np.maximum(cv2.dilate(pm[bx],np.ones((3,3),np.uint8))/255.,(im[...,3]>.02)).astype(np.float32),(0,0),.8))[...,None]*k
    F[bx]=F[bx]*(1-mk)+q*mk
def frame(t):
    t=t%DUR; F=A.copy(); page(F,t)
    for (x,yf,h),R in balls(t):
        rad=RAD(yf); gx,gy=x-X0,yf-Y0; k=1/(1+h/45); s=np.exp(-(((xx-(gx-7-h*.25))/(rad*(1.15+h/160)))**2+((yy-(gy-3))/(rad*.42*(1+h/160)))**2)); F*=(1-.62*k*s)[...,None]
        ball(F,x,yf-rad*.86-h,rad,R)
    F*=1+GLOW*lamp(t); O=P.copy(); O[Y0:Y0+PH,X0:X0+PW]=F; return np.clip(O,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[0,2.8,3.6]); T=[0,2.1,2.45,2.62,2.8,3.05,3.2,3.4,3.8,4.4,8.0,9.2]
        Image.fromarray(np.vstack([np.hstack([frame(x)[900:1183,64:624] for x in T[i:i+3]]) for i in range(0,12,3)])).save("z.png")
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[690:790,560:720],(640,400),interpolation=cv2.INTER_CUBIC) for x in (0,2.55,2.9)]),np.hstack([cv2.resize(frame(x)[1040:1180,330:554],(640,400),interpolation=cv2.INTER_CUBIC) for x in (0,3.2,3.6)])])).save("e.png")
    else: run(frame,"desk.wav","Penorga_If_I_Loved_You_Less.mp4")

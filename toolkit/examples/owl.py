import sys; sys.path[:0]=["../toolkit","."]
from base import *
from owl_parts import OWL,LV,RAKE,raw
# "I like work: it fascinates me." An owl on an empty basket watches the leaves pile up, until the wind does the job.
B=quote_poster(["\u201cI like work: it fascinates me.","I can sit and look at it for hours.\u201d"],"Jerome K. Jerome",y=290)
rng=np.random.default_rng(8); yy0,xx0=np.mgrid[0:H,0:W].astype(np.float32)
def key(t,ks):
    t=t%DUR
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
def prem(s): return np.dstack([s[...,:3]*s[...,3:]/255,s[...,3:]]).astype(np.float32)
def put(F,q,x0,y0):                       # premultiplied layer, clipped to the page
    h,w=q.shape[:2]; a,b,c,d=max(0,x0),min(W,x0+w),max(0,y0),min(H,y0+h)
    if a<b and c<d: q=q[c-y0:d-y0,a-x0:b-x0]; F[c:d,a:b]=F[c:d,a:b]*(1-q[...,3:]/255)+q[...,:3]
def blob(F,cx,cy,rx,ry,g,n=2.):
    a,b,c,d=max(0,int(cx-2*rx)),min(W,int(cx+2*rx)),max(0,int(cy-2.4*ry)),min(H,int(cy+2.4*ry))
    if a<b and c<d: F[c:d,a:b]*=1-(np.exp(-(np.abs((xx0[c:d,a:b]-cx)/rx)**n+((yy0[c:d,a:b]-cy)/ry)**2))*g)[...,None]*np.array((.62,.70,.80),np.float32)
# ---------------------------------------------------------------- basket and owl
K,OX,OY=.70,33.,629.; CUT=650-20                         # the weave below the rim is made shallower
S=OWL.copy(); lo=S[CUT:]; lo=cv2.resize(prem(lo),(lo.shape[1],int(lo.shape[0]*.62)),interpolation=cv2.INTER_AREA); SP=np.vstack([prem(S[:CUT]),lo])
SH,SW=SP.shape[:2]; BX0,BY0,BX1,BY1=30,600,500,1250
VX,VY=np.meshgrid(np.arange(BX0,BX1),np.arange(BY0,BY1)); UU=((VX-OX)/K).astype(np.float32); VV=((VY-OY)/K).astype(np.float32)
EY=[(285.8,115.8,286.7,114.2),(380.0,115.8,379.2,114.2)]
b8=np.clip(raw,0,255).astype(np.uint8); m=np.zeros(b8.shape[:2],np.uint8)
for x,y,px,py in EY: cv2.circle(m,(int(round(px)),int(round(py))),11,255,-1)
IRIS=cv2.inpaint(b8,m,6,cv2.INPAINT_TELEA).astype(np.float32)
m2=np.zeros(b8.shape[:2],np.uint8)
for x,y,_,_ in EY: cv2.circle(m2,(int(round(x)),int(round(y))),22,255,-1)
SKIN=cv2.inpaint(b8,m2,5,cv2.INPAINT_TELEA).astype(np.float32); SKIN=cv2.GaussianBlur(SKIN,(0,0),2.2)
nz=cv2.GaussianBlur(np.random.default_rng(4).normal(0,1,(60,60)).astype(np.float32),(0,0),sigmaX=.7,sigmaY=1.5); nz/=nz.std()
def eyes(gx,gy,lid,wide):
    q=SP.copy()
    for x,y,_,_ in EY:
        xi,yi=int(x),int(y); s=(slice(yi-30,yi+30),slice(xi-30,xi+30)); Y,X=np.mgrid[yi-30:yi+30,xi-30:xi+30].astype(np.float32); X-=x; Y-=y; r=np.hypot(X,Y)
        cur=raw[s].copy(); ins=(1-sm(16.6,18.2,r))[...,None]; ir=IRIS[s]*(1-.10*sm(-4,-17,Y))[...,None]; cur=cur*(1-ins)+ir*ins
        pr=8.9+2.6*wide; d=np.hypot(X-gx,Y-gy+1); pu=((1-sm(pr-.9,pr+.9,d)))[...,None]*ins; cur=cur*(1-pu)+np.array((24,22,24),np.float32)*pu
        for hx,hy,ax,ay,al in ((3.4,-5.6,2.3,1.9,.92),(-3.2,-4.8,2.9,1.5,.24)):
            h=(1-sm(.6,1.2,np.hypot((X-hx-.6*gx)/ax,(Y-hy-.6*gy)/ay)))[...,None]*al*ins; cur=cur*(1-h)+np.array((246,247,250),np.float32)*h
        if lid>.01:      # a feathered lid comes down from under the brow; the last bit is met by the lower one
            e=-19.5+26.5*lid; bow=-4.*lid+3.*(1-lid); edge=e+bow*(X/18)**2; low=19.5-(19.5-7.6)*float(sm(.5,1,lid))-4.*(X/18)**2*float(sm(.5,1,lid)); shut=float(sm(.55,1,lid))
            tone=np.array((203,184,156),np.float32); base=SKIN[s]*.35+tone*.65; dome=1+.075*np.exp(-((X+3)**2/150+(Y+4)**2/70))-.10*np.exp(-((Y+18)/5)**2)-.09*sm(12,20,r)
            L_=base*(dome+.075*nz)[...,None]; reach=17.8+3.4*shut; soft=1.0+2.6*shut
            cv=np.maximum(1-sm(-.9,.9,Y-edge),sm(-.9,.9,Y-low)*min(1,shut*4))*(1-sm(reach-soft,reach+soft,r)); cur=cur*(1-cv[...,None])+L_*cv[...,None]
            sh=np.exp(-np.clip(Y-edge,0,99)/2.6)*(Y>edge)*(1-sm(16.4,18,r))*.42*min(1,3*lid)*(1-shut); cur*=(1-sh)[...,None]
            ln=(np.exp(-((Y-edge)/(1.25+.35*shut))**2)*(1-sm(15.6,18.4,np.abs(X)))*(1-sm(17.5,19.5,r))*min(1,lid*4)*.85)[...,None]; cur=cur*(1-ln)+np.array((52,38,28),np.float32)*ln
        q[yi-30-20:yi+30-20,xi-30-20:xi+30-20,:3]=cur
    return q
NK=(335.,205.)
def owlpose(t):
    i=int(round(t*FPS))%NF; gx,gy=GE[i]; hx,hy=GH[i]; p=TAU*t/DUR
    hit=t-HIT; ring=(math.exp(-hit/.28)*math.sin(11*hit) if 0<hit<3 else 0.)
    gu=pulse(t,8.0,8.5,9.1,9.9)
    tilt=key(t,[(0,2),(.5,2),(1.3,-5),(1.9,-5),(2.6,6),(3.1,6),(3.9,-4),(4.6,-6),(5.4,0),(6.0,0),(7.05,0),(7.5,5.5),(8.0,5.5),(8.75,-5),(9.4,-4),(10.2,0),(11.0,3),(12,2)])
    return dict(gx=6.0*gx,gy=5.2*gy,fx=17*hx,fy=13*hy,tilt=math.radians(tilt+.5*math.sin(3*p)),bob=9*ring+4*hy+3*gu-3*pulse(t,6.3,6.6,7.0,7.3),puff=.010*math.sin(4*p)+.030*pulse(t,5.98,6.15,6.4,7.0)+.012*gu,ruf=gu,
        lid=max(.13+.0*gu,.34*pulse(t,7.15,7.4,8.0,8.2),.40*pulse(t,8.05,8.35,9.0,9.5),pulse(t,.50,.60,.62,.76),pulse(t,3.42,3.52,3.54,3.68),pulse(t,7.12,7.24,7.28,7.44),pulse(t,10.05,10.28,10.5,10.8))*(1-pulse(t,6.02,6.14,6.8,7.0)),wide=pulse(t,6.02,6.14,6.7,7.1))
def crown(P,p=(337.,40.)):
    a=P["tilt"]; x,y=p[0]-NK[0],p[1]-NK[1]; c,s=math.cos(a),math.sin(a); return OX+K*(NK[0]+c*x-s*y),OY+K*(NK[1]+s*x+c*y+P["bob"])
def draw_owl(F,t,P):
    u,v=UU,VV; body=1-sm(430,503,v)
    v=v-P["bob"]*(1-sm(150,380,v)); w=1-sm(165,262,v); a=-P["tilt"]*w; c,s=np.cos(a),np.sin(a); X,Y=u-NK[0],v-NK[1]; u,v=NK[0]+c*X-s*Y,NK[1]+s*X+c*Y
    rr=((u-334)/118)**2+((v-122)/92)**2; f=np.clip(1-rr,0,1)**2; u=u-P["fx"]*f; v=v-P["fy"]*f
    tor=sm(170,300,v)*(1-sm(420,500,v)); u=u-(u-332)*P["puff"]*tor*2.2
    if P["ruf"]>.001:    # the wind runs through the feathers from left to right
        q=P["ruf"]*body*sm(30,110,v); u=u-q*(2.6*np.sin(v/12+u/40+TAU*3*t)*sm(60,150,np.abs(u-334))-5*sm(500,120,v)); v=v-q*2.4*np.sin(u/19+TAU*3*t+v/40)
    q=cv2.remap(eyes(P["gx"],P["gy"],P["lid"],P["wide"]),(u-20).astype(np.float32),(v-20).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); put(F,q,BX0,BY0)
# ---------------------------------------------------------------- rake lying on the ground
def rake():
    A=np.zeros((230,560,4),np.float32); ss=2; Y,X=np.mgrid[0:230*ss,0:560*ss].astype(np.float32); X=(X+.5)/ss+490; Y=(Y+.5)/ss+1080
    th,f,k=math.radians(11),.45,.655; hx,hy=562.,1198.; gx,gy=(X-hx)/k,(Y-hy)/k/f; c,s=math.cos(th),math.sin(th); a=c*gx-s*gy; b=s*gx+c*gy
    R=prem(RAKE); hd=R.copy(); hd[:,92:]=0; hn=R.copy(); hn[:,:80]=0; hn[:98]=0; hn[141:]=0; col=raw[785:797,900:1490].mean((0,1)); ya,xa=np.mgrid[0:R.shape[0],0:R.shape[1]]; fill=((xa>105)&(xa<788)&(np.abs(ya-(119.5+(xa-130)*.004))<8.5)&(hn[...,3]<250))
    hn[fill]=np.r_[col*.9,255.]
    rm=lambda q,u,v:cv2.remap(q,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    h1=rm(hd,a+80,b+119.5); v=np.clip(np.abs(b)*f/1.02,0,999)*np.sign(b); h2=rm(hn,a+80,v+119.5+.004*a); q=h2+h1*(1-h2[...,3:]/255); return cv2.resize(q,(560,230),interpolation=cv2.INTER_AREA)
RK=rake()
# ---------------------------------------------------------------- leaves: thin curled cards that rock in the air
LP=[]
for i,s in enumerate(LV):
    q=prem(s); ys,xs=np.where(s[...,3]>128); hh=ys.max()-ys.min(); c=(np.median(xs),ys.min()+hh*.44); LP.append((cv2.resize(q,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),(c[0]/2,c[1]/2)))
def leaf(i,x,y,yaw,pitch,roll,curl,sc):
    """returns patch, x0, y0. angles in degrees; pitch 0 faces us, about 68 lies on the ground."""
    tex,(cu,cv)=LP[i]; ss=2; R_=86; ix,iy=int(math.floor(x)),int(math.floor(y)); Y,X=np.mgrid[0:2*R_*ss,0:2*R_*ss].astype(np.float32); X=(X+.5)/ss-R_-(x-ix); Y=(Y+.5)/ss-R_-(y-iy)
    a,b,c=map(math.radians,(yaw,pitch,roll)); Rz=lambda q:np.array([[math.cos(q),-math.sin(q),0],[math.sin(q),math.cos(q),0],[0,0,1]]); Rx=np.array([[1,0,0],[0,math.cos(b),-math.sin(b)],[0,math.sin(b),math.cos(b)]]); Ry=np.array([[math.cos(c),0,math.sin(c)],[0,1,0],[-math.sin(c),0,math.cos(c)]])
    M=Rx@Ry@Rz(a); k=2*sc; A=np.linalg.inv(M[:2,:2]*k); r3=M[:2,2]*k; u=A[0,0]*X+A[0,1]*Y; v=A[1,0]*X+A[1,1]*Y
    for _ in range(4): z=-curl*(u*u*1.25+v*v*.5)/62; z=np.clip(z,-40,40); x1,y1=X-r3[0]*z,Y-r3[1]*z; u=.35*u+.65*(A[0,0]*x1+A[0,1]*y1); v=.35*v+.65*(A[1,0]*x1+A[1,1]*y1)
    q=cv2.remap(tex,(u+cu).astype(np.float32),(v+cv).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    n=M[:,2]; g=np.clip(.90+.13*(n[2]-.4)-.10*n[0]+.0022*curl*u*2,.70,1.10); q[...,:3]*=g[...,None]
    return cv2.resize(q,(2*R_,2*R_),interpolation=cv2.INTER_AREA),ix-R_,iy-R_
NF=int(DUR*FPS); beat=.6; HIT=6.0
#    sprite  x    y   yaw  beat it lands on
LS=[(1,742,1222, 35,19.0),(0,905,1150,-60,19.8),(3,620,1148,110,.5),(5,836,1206,200,1.5),(4,662,1226,-20,2.5),(7,978,1212,75,3.5),(6,756,1156,150,4.5),(2,574,1200,-75,5.5),(1,882,1238,-140,6.25),(3,930,1184,20,7),(0,700,1186,65,7.5),(7,808,1178,-35,8.5),(5,612,1240,120,9.0),(4,872,1200,40,6.75),(2,1000,1238,-10,8.0),(3,772,1246,-100,9.3),(1,664,1196,-160,9.6)]
L=[dict(i=a,x=float(b),y=float(c),yaw=d,t=e*beat,D=rng.uniform(2.2,2.7),y0=rng.uniform(590,690),x0=rng.uniform(1170,1210),ph=rng.uniform(0,TAU),w=rng.uniform(4.2,5.2),sp=rng.choice([-1,1])*rng.uniform(70,130),j=rng.uniform(0,.28),tl=rng.uniform(-9,9),cu=rng.uniform(.16,.34),sc=(.45+.0009*(c-1150))*(1.08 if a in(3,5) else 1.),k=n) for n,(a,b,c,d,e) in enumerate(LS)]
L[0]["D"]=1.9; L[1]["D"]=2.0
def state(l,t):
    """x,y,yaw,pitch,roll,height above ground (0..1), or None when it is off the page"""
    u=(t-l["t"]+1.2)%DUR-1.2; go=(8.12+(1000-l["x"])/1500+l["j"]-l["t"]+1.2)%DUR-1.2    # seconds since landing; when the wind takes it
    if u>go+1.3: u-=DUR
    if u<0:
        s=1+u/l["D"]; 
        if s<=0: return None
        r=1-s; e=float(sm(0,.16,r)); sw=math.sin(l["w"]*u+l["ph"])
        x=l["x"]+(l["x0"]-l["x"])*r**1.35+30*e*sw; y=l["y"]+(l["y0"]-l["y"])*r**1.12-13*e*math.cos(2*(l["w"]*u+l["ph"]))-0*e
        return x,y,l["yaw"]+l["sp"]*r*1.5,68-e*(34+20*math.sin(l["w"]*u+l["ph"]+.9)),l["tl"]*(1-e)+e*36*math.cos(l["w"]*u+l["ph"]),r
    if u<go:
        w=math.exp(-u/.16)*math.sin(16*u)*9 if u<1.2 else 0.; tr=float(sm(go-.45,go,u)); return l["x"],l["y"]-1.5*tr,l["yaw"],68-w-7*tr*(1+math.sin(38*u+l["ph"])),l["tl"]+tr*5*(1+math.sin(31*u+l["ph"])),0.
    v=u-go
    if v>1.7: return None
    x=l["x"]-90*v-760*v*v; back=l["y"]<1180; e=float(sm(0,.35,v)); h=min(1.,v/1.1)
    return x,l["y"]-((250 if back else 100)+70*math.sin(l["ph"]))*float(sm(0,.85,v))-14*e*math.sin(9*v+l["ph"]),l["yaw"]+l["sp"]*2.6*v*v**.4,68-e*(30+24*math.sin(8*v+l["ph"])),l["tl"]*(1-e)+e*38*math.sin(7*v+l["ph"]),h
HL=dict(i=7,D=2.9,y0=600.,x0=1180.,yaw=-28.,sc=.40)
def hatstate(t,P):
    cx,cy=crown(P); u=t-HIT; go=2.42
    if -HL["D"]<u<0:
        r=-u/HL["D"]; e=float(sm(0,.14,r)); a=4.6*u+.6; return cx+(HL["x0"]-cx)*r**1.2+26*e*math.sin(a),cy+(HL["y0"]-cy)*r**.9-20*math.sin(math.pi*r)*0-10*e*math.cos(2*a)+34*math.sin(math.pi*r)*1.4,HL["yaw"]+70*r,46-e*(26+18*math.sin(a+.9)),e*34*math.cos(a)+(1-e)*6,.30*e-.17*(1-e)
    if 0<=u<go:
        w=math.exp(-u/.2)*math.sin(14*u)*8; tr=float(sm(go-.5,go,u)); return cx,cy,HL["yaw"]+math.degrees(P["tilt"]),46-w-8*tr*(1+math.sin(34*u)),6+w-5*tr,-.17
    v=u-go
    if 0<=v<1.7: e=float(sm(0,.3,v)); return cx-60*v-620*v*v,cy-46*math.sin(min(v,1.2)*2.2)+6*e*math.sin(8*v),HL["yaw"]+230*v**1.4,46-e*(24+20*math.sin(8*v)),6+e*34*math.sin(7*v),-.17+.47*e
    return None
# ---------------------------------------------------------------- where the owl looks
EYEP=np.array((266.,712.))
def target(t):
    g=lambda k:(lambda s:None if s is None else (s[0],s[1]))(state(L[k],t))
    for a,b,k in ((0,.42,2),(.62,1.62,4),(1.85,2.85,6),(3.1,3.92,8),(4.05,4.75,11),(11.0,11.55,0)):
        if a<=t<b: return g(k)
    if 10.15<=t<10.9 or 5.45<=t<6.05 or 7.2<=t<8.15: return None                            # straight at us
    if 6.05<=t<7.2: return (EYEP[0]+20,EYEP[1]-330)                                          # what is on my head
    if 8.15<=t<9.85: k=float(sm(9.5,9.85,t)); return (max(-260,820-1150*max(0,t-8.25))*(1-k)+740*k,1060+130*k)                                 # there it goes
    return (740,1190)
def gaze():
    G=np.zeros((NF,2))
    for i in range(NF):
        z=target(i/FPS)
        if z is not None: d=np.array(z)-EYEP; G[i]=np.clip(d/np.array((520.,430.)),-1,1)
    def cs(a,s): k=np.exp(-.5*(np.arange(-40,41)/s)**2); k/=k.sum(); return np.stack([np.convolve(np.r_[a[-40:,j],a[:,j],a[:40,j]],k,"valid") for j in (0,1)],1)
    return cs(G,1.7),cs(G,4.2)
GE,GH=gaze()
# ---------------------------------------------------------------- still parts
BGD=B.copy(); blob(BGD,33+.7*327,1221,168,10,.42,4.); blob(BGD,33+.7*340,1226,190,17,.16,4.)
a=RK[...,3]/255; z=np.zeros((H,W),np.float32); z[1080:1310,490:1050]=a; sh=cv2.GaussianBlur(np.roll(z,(6,3),(0,1)),(0,0),3.2)*.40; BGD*=1-sh[...,None]*np.array((.62,.70,.80),np.float32); put(BGD,RK,490,1080)
REST={}
def rest(n):
    if n not in REST:
        l=L[n]; REST[n]=leaf(l["i"],l["x"],l["y"],l["yaw"],68,l["tl"],l["cu"],l["sc"])
    return REST[n]
def shadow(F,q,x0,y0,g,dx=3,dy=6,bl=3.):
    a=cv2.GaussianBlur(q[...,3],(0,0),bl)/255*g; h,w=a.shape; x0+=dx; y0+=dy; A,Bb,C,D=max(0,x0),min(W,x0+w),max(0,y0),min(H,y0+h)
    if A<Bb and C<D: F[C:D,A:Bb]*=1-a[C-y0:D-y0,A-x0:Bb-x0][...,None]*np.array((.60,.70,.80),np.float32)
def frame(t):
    t=t%DUR; F=BGD.copy(); P=owlpose(t); air=[]
    for n,l in enumerate(L):
        s=state(l,t)
        if s is None: continue
        x,y,ya,pi_,ro,h=s; still=(h==0 and abs(pi_-68)<.02 and ya==l["yaw"])
        if h>0:
            blob(F,x,l["y"]+4,44,13,.26*max(0.,1-2.2*h)**1.0); air.append((n,s)); continue
        q=rest(n) if still else leaf(l["i"],x,y,ya,pi_,ro,l["cu"],l["sc"]); shadow(F,*q,.36); put(F,*q)
    fly=lambda n,s:put(F,*leaf(L[n]["i"],*s[:5],L[n]["cu"],L[n]["sc"]))
    for n,s in air:
        if L[n]["y"]<1180: fly(n,s)
    draw_owl(F,t,P)
    for n,s in air:
        if L[n]["y"]>=1180: fly(n,s)
    s=hatstate(t,P)
    if s:
        x,y,ya,pi_,ro,cu=s; q=leaf(HL["i"],x,y,ya,pi_,ro,cu,HL["sc"])
        if 0<=t-HIT<2.42: q0=q[0].copy(); keep=(yy0[:172,:172]+q[2]>OY+K*40+4); q0[...,3]*=keep; shadow(F,q0,q[1],q[2],.30,1,5,2.5)
        put(F,*q)
    return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[0,5.2,6.6]); T=[.1,1.2,2.4,3.6,4.4,5.3,5.9,6.4,7.2,7.8,8.4,8.8,9.2,10.3,11.2,11.8]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[560:1290],(540,365),interpolation=cv2.INTER_AREA) for x in T[i:i+4]]) for i in range(0,16,4)])).save("z.png")
        Image.fromarray(np.hstack([cv2.resize(frame(x)[620:860,150:390],(480,480),interpolation=cv2.INTER_CUBIC) for x in (6.5,7.8,10.18,10.4)])).save("e.png"); Image.fromarray(frame(5.9)).save("f.png"); Image.fromarray(np.vstack([np.hstack([frame(x)[600:1290] for x in z]) for z in ((8.5,8.8),(9.0,9.25))])).save("g.png")
    else: run(frame,"owl.wav","owl-likes-work.mp4")

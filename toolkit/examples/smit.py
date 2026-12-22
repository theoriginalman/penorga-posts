import sys; sys.path.insert(0,"../toolkit")
from base import *
raw=np.asarray(Image.open("smit_raw.png").convert("RGB"),np.float32)
CA=cutout(raw,(30,490,170,815),22); PO=cutout(raw,(510,890,560,940),22); BA=cutout(raw,(980,1415,40,545),22); FL=cutout(raw,(1100,1465,615,915),16)
B=word_poster("Smitten","SMIT-n","adjective",["Suddenly and completely","charmed by someone."])
GX,GND=392.,1262.; KP,KC,KB,KF=.53,.47,.46,.26
yy0,xx0=np.mgrid[0:H,0:W].astype(np.float32)
B*=1-(np.exp(-(np.abs((xx0-GX-4)/98)**3+((yy0-GND+1)/8)**2))*.36)[...,None]*np.array((.62,.68,.78),np.float32)
# pot, back then front lip
pY,pX=np.mgrid[1060:1275,280:510].astype(np.float32); qx=(pX-GX)/KP+699; qy=(pY-GND)/KP+920
pot=cv2.remap(PO,(qx-510).astype(np.float32),(qy-560).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
lip=pot.copy(); lip[...,3]*=sm(-1.2,1.2,qy-(596+13*np.sqrt(np.clip(1-((qx-699)/158)**2,0,1)))); BGD=B.copy(); over(BGD,pot,280,1060)
BY=GND+(603-920)*KP+3; HC=600*KC            # where the cactus stands, its height
a=CA[...,3]>128; WID=np.array([(np.nonzero(r)[0].max()-np.nonzero(r)[0].min())/2 if r.any() else 0 for r in a]); MID=np.array([(np.nonzero(r)[0].max()+np.nonzero(r)[0].min())/2 if r.any() else 230 for r in a])
def fwd(x,y,s):          # x across, y up from the soil (screen px) -> screen
    lean,sx,sy=s; y=y*sy; x=x*(1+(sx-1)*math.sin(math.pi*min(1,max(0,y/HC)))); k=lean/HC
    if abs(k)<1e-7: return GX+x,BY-y,0.
    f=k*y; return GX+(1-math.cos(f))/k+x*math.cos(f),BY-(math.sin(f)/k-x*math.sin(f)),f
def cactus(F,s):
    lean,sx,sy=s; y0,y1,x0,x1=780,1130,200,640; Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32); X=X-GX; Y=BY-Y; k=lean/HC
    if abs(k)>1e-6: R=1/k; sg=np.sign(R); f=np.arctan2(Y*sg,(R-X)*sg); r=np.hypot(R-X,Y)*sg; x=R-r; y=f*R
    else: x,y=X,Y
    x=x/(1+(sx-1)*np.sin(np.pi*np.clip(y/HC,0,1))); y=y/sy
    q=cv2.remap(CA,(x/KC+260-30).astype(np.float32),(790-y/KC-170).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); over(F,q,x0,y0)
# spines grow from the ribs
rng=np.random.default_rng(5); SP=[]
for ri,o in enumerate((-1.,-.83,-.49,-.01,.475,.84,1.)):
    edge=abs(o)==1
    for yr in np.arange(232+(ri%2)*30,742,60 if not edge else 44):
        w=WID[int(yr)-170]; x=(MID[int(yr)-170]+30-260+o*w*(.985 if edge else 1))*KC; y=(790-yr)*KC; n=np.array([o*1.0,.16+.75*max(0,(y/HC-.72)/.28)])
        for j,d in enumerate((-.62,-.2,.25,.68) if edge else (-1.15,-.55,0,.55,1.15)):
            an=math.atan2(n[0],n[1]) if edge else math.radians(d*62)+o*.5; an+=d*(.75 if edge else 0)+rng.normal(0,.07)
            SP.append((x,y,an,(17 if edge else 9.5+4*abs(o))*rng.uniform(.85,1.12),o,rng.uniform(0,TAU)))
for an in np.linspace(-.75,.75,9): SP.append((math.sin(an)*30,HC-3-5*abs(an),an+rng.normal(0,.05),16*rng.uniform(.9,1.1),an,rng.uniform(0,TAU)))
def flat(t,o,y):   # 0 = out, 1 = pulled in; the side facing the balloon goes first
    d=.42*(1-o)/2*1.6+.55*(1-y/HC); a=float(sm(3.75+d,4.2+d,t)); r=.30*abs(o)+.25*(y/HC); return a*(1-float(sm(10.35+r,10.6+r,t)))
def spines(F,s,t):
    K=4; x0,y0,w,h=200,770,440,370; L=np.zeros((h*K,w*K),np.uint8); puff=1+.16*pulse(t,1.3,1.6,2.6,3.2); qv=pulse(t,3.15,3.3,3.6,3.8)
    for x,y,an,ln,o,ph in SP:
        f=flat(t,o,y); pop=1+.22*math.sin(math.pi*float(sm(10.5,11.3,t))); l=ln*(1-.86*f)*puff*pop; a2=an+(1.0*np.sign(an+1e-3)*f)+.10*qv*math.sin(TAU*9*t+ph)
        px,py,fi=fwd(x,y,s); a2+=fi; e=(px+l*math.sin(a2),py-l*math.cos(a2)); P=lambda p:(int((p[0]-x0)*K),int((p[1]-y0)*K))
        m=((px+e[0])/2,(py+e[1])/2); cv2.line(L,P((px,py)),P(m),225,7,cv2.LINE_AA); cv2.line(L,P(m),P(e),205,4,cv2.LINE_AA)
    a=cv2.resize(L,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255*.9; F[y0:y0+h,x0:x0+w]=F[y0:y0+h,x0:x0+w]*(1-a)+np.array((112,78,54),np.float32)*a
def flower(F,s,t):
    o=float(sm(6.7,8.1,t)*(1-sm(9.5,10.7,t))); 
    if o<.01: return
    px,py,fi=fwd(2,HC-7,s); x0,y0=int(px-80),int(py-110); Y,X=np.mgrid[y0:y0+130,x0:x0+160].astype(np.float32); X=X-px; Y=py-Y
    g=KF*(.18+.82*float(sm(0,.75,o))); an=np.arctan2(X,np.maximum(Y,-40))-fi*1.1; r=np.hypot(X,Y)/g; op=.30+.70*float(sm(.25,1,o)); an=an/op; r=r/(1+.10*(1-op))
    an=np.where(np.abs(an)<1.9,an,9); q=cv2.remap(FL,(1281-1100+r*np.sin(an)).astype(np.float32),(897-615-r*np.cos(an)).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    q[...,3]*=(np.abs(an)<3)*min(1,o*8); over(F,q,x0,y0)
# balloon path, body language
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
TX=585.
def balloon(t):
    p=TAU*t/DUR; near=pulse(t,5.4,6.4,8.7,9.6); x=key(t,[(0,822),(.4,822),(3.3,712),(5.0,706),(6.35,TX),(8.8,TX),(11.7,822),(12,822)])
    y=key(t,[(0,800),(.4,800),(3.3,838),(5.0,834),(6.35,884),(8.8,884),(11.7,800),(12,800)]); b=1-.72*near
    x+=b*7*math.sin(2*p)+near*2.6*math.sin(4*p); y+=b*9*math.sin(3*p+.7)+near*2.4*math.sin(4*p+1); tl=b*.07*math.sin(2*p+.9)+key(t,[(0,0),(1.4,-.09),(3.3,0),(5.3,0),(5.9,-.08),(6.8,-.10),(8.8,-.10),(9.8,.12),(11.7,0),(12,0)])
    hit=pulse(t,6.15,6.45,8.6,9.0)+.7*(math.exp(-(t-6.4)/.28)*math.sin(14*(t-6.4)) if t>6.4 else 0); return x,y,tl,1-.035*hit,1+.028*hit
def body(t):
    p=TAU*t/DUR; near=pulse(t,5.9,6.6,8.6,9.2); lean=key(t,[(0,-.03),(1.2,-.03),(2.1,.25),(3.05,.27),(3.42,-.15),(5.2,-.11),(6.35,.24),(8.8,.24),(9.7,.36),(10.2,.35),(11.5,-.03),(12,-.03)])+near*.014*math.sin(4*p)
    sy=1+.045*pulse(t,1.2,1.9,2.9,3.3)+.03*pulse(t,3.7,4.1,5.0,5.5)-.03*pulse(t,5.5,6.5,8.6,9.4)+.008*math.sin(4*p); sx=1-.06*pulse(t,3.7,4.1,5.0,5.5)+.045*pulse(t,5.5,6.5,8.6,9.4)
    if t>3.35: sy-=.03*math.exp(-(t-3.35)/.2)*math.sin(16*(t-3.35))
    return lean,sx,sy
# string: a real hanging chain, run twice so it repeats
NS,SEG,DT=16,13.2,1/240
def knot(t): x,y,tl,sx,sy=balloon(t%DUR); r=(531-292)*KB*sy; return np.array([x-r*math.sin(tl)*1.0,y+r*math.cos(tl)])
P=np.array([knot(0)+[0,i*SEG] for i in range(NS)]); Q=P.copy(); ST=np.zeros((int(DUR*FPS),NS,2))
for i in range(int(2*DUR/DT)):
    t=i*DT; v=(P-Q)*.988; Q=P.copy(); P=P+v; P[:,1]+=520*DT*DT; P[:,0]+=np.sin(TAU*3*t/DUR+np.arange(NS)*.35)*26*DT*DT*np.linspace(0,1,NS); P[0]=knot(t)
    for _ in range(14):
        d=P[1:]-P[:-1]; l=np.hypot(d[:,0],d[:,1])[:,None]; c=d*(1-SEG/l)*.5; P[1:]-=c; P[:-1]+=c; P[0]=knot(t)
    if i%8==0 and i*DT>=DUR-1e-6: ST[int(round((t-DUR)*FPS))%360]=P
def string(F,i):
    from numpy import interp
    p=ST[i]; u=np.linspace(0,NS-1,90); c=np.stack([interp(u,range(NS),p[:,0]),interp(u,range(NS),p[:,1])],1); c=np.stack([cv2.GaussianBlur(np.pad(c[:,j],12,mode="reflect",reflect_type="odd").astype(np.float32)[None],(0,0),3)[0,12:-12] for j in (0,1)],1)
    g=np.linspace(0,1,90); c[:,0]+=9*g*np.sin(g*7.5+TAU*2*i/360)*sm(0,.25,g)
    K=4; x0,y0,w,h=430,880,560,400; L=np.zeros((h*K,w*K),np.uint8); cv2.polylines(L,[np.round((c-[x0,y0])*K).astype(np.int32)],False,235,8,cv2.LINE_AA)
    a=cv2.resize(L,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255*.85; F[y0:y0+h,x0:x0+w]=F[y0:y0+h,x0:x0+w]*(1-a)+np.array((128,104,88),np.float32)*a
def frame(t):
    t=t%DUR; F=BGD.copy(); s=body(t); string(F,int(round(t*FPS))%360); cactus(F,s); spines(F,s,t); flower(F,s,t); over(F,lip,280,1060)
    x,y,tl,sx,sy=balloon(t); x0,y0=int(x-140),int(y-150); Y,X=np.mgrid[y0:y0+310,x0:x0+280].astype(np.float32); X-=x; Y-=y; c,z=math.cos(tl),math.sin(tl)
    q=cv2.remap(BA,((c*X+z*Y)/KB/sx+1197-980).astype(np.float32),((-z*X+c*Y)/KB/sy+292-40).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); over(F,q,x0,y0)
    return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    print("chain repeats within px:",np.abs(ST[0]-P).max().round(2))
    if sys.argv[1]=="p":
        check(frame,[.1,2.6,3.6,5.2,7.6,10.0,10.6,11.3,11.9]); Image.fromarray(np.hstack([frame(3.5)[760:1280,240:840],frame(7.6)[760:1280,240:840]])).save("z.png")
    else: run(frame,"smit.wav","smitten-cactus.mp4")

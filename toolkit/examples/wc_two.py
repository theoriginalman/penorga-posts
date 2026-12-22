import sys
exec(open("wc_two_still.py").read().split('if __name__')[0])
base=np.clip(STILL,0,255).astype(np.float32); K=.62; WY=1066.0
class Bird:
    def __init__(s,nm,x0,cx,eyes,toes):
        s.sp=np.load(f"/home/claude/wc/two_{nm}.npy"); s.cx=cx-x0; s.fy=688-130; s.eyes=[(x-x0,y-130) for x,y in eyes]
        b=np.clip(s.sp[...,:3],0,255).astype(np.uint8); m=np.zeros(b.shape[:2],np.uint8)
        for e in s.eyes: cv2.circle(m,e,21,255,-1)
        L=cv2.inpaint(b,m,11,cv2.INPAINT_TELEA).astype(np.float32); g=s.sp[...,:3]-cv2.GaussianBlur(s.sp[...,:3],(0,0),4)
        for x,y in s.eyes:
            q=g[y-78:y-34,x-22:x+22]; L[y-22:y+22,x-22:x+22]+=.8*q*(m[y-22:y+22,x-22:x+22,None]>0)
        s.L=np.clip(L,0,255); yy,xx=np.mgrid[0:b.shape[0],0:b.shape[1]].astype(np.float32); s.yy,s.xx=yy,xx
        s.toe=np.zeros(b.shape[:2],np.float32)
        for t in toes: s.toe+=sm(t-x0-32,t-x0-24,xx)*(1-sm(t-x0+24,t-x0+32,xx))*sm(655-130,664-130,yy)*(1-sm(716-130,724-130,yy))
        s.dark=1-sm(120,165,s.sp[...,:3].mean(2))
    def tex(s,e):
        if e<.01: return s.sp
        q=s.sp.copy()
        for x,y in s.eyes:
            r=np.hypot(s.xx-x,s.yy-y); a=(1-sm(18,21.5,r))*(1-sm(-1.5,1.5,s.yy-(y-20+40*e)))
            c=q[...,:3]*(1-a[...,None])+s.L*a[...,None]
            if e>.6:
                ln=np.exp(-((s.yy-(y+7-0.030*(s.xx-x)**2))/2.0)**2)*(np.abs(s.xx-x)<15)*sm(.6,1,e)*.92
                c=c*(1-ln[...,None])+np.array((48,34,28),np.float32)*ln[...,None]
            q[...,:3]=c
        return q
A=Bird("A",140,368,((321,264),(422,263)),(310,426)); B=Bird("B",880,1164,((1114,348),(1213,347)),(1091,1230))
XA0,XB=196.0,786.0; XA1=XB-(201+157)*K+13
HOPS=[(1.05,0,1),(2.0,1,2),(3.0,2,3),(9.35,3,2),(10.1,2,1),(10.85,1,0)]; TH_=.40
def ax(t):
    n=0
    for t0,a,b in HOPS:
        if t>=t0+TH_: n=b
        elif t>=t0: s=(t-t0)/TH_; return XA0+(XA1-XA0)*(a+(b-a)*s)/3,s
    return XA0+(XA1-XA0)*n/3,None
# wire: a real damped string carrying two weights, stepped until it repeats
DT=1/600; NN=int(DUR/DT); om=TAU*2.0; ze=.24; LA=np.zeros(NN); LB=np.zeros(NN); la=lb=1.; va=vb=0.
for lp in range(3):
    for i in range(NN):
        t=i*DT; x,s=ax(t); on=0. if s is not None else 1.
        for t0,_,_ in HOPS:
            if t0-.12<t<t0: on+=.7*math.sin(math.pi*(t-t0+.12)/.12)          # pushes off
            if t0+TH_<=t<t0+TH_+.07: on+=1.1                                   # lands
        va+=(om*om*(on-la)-2*ze*om*va)*DT; la+=va*DT; vb+=(om*om*(1.15-lb)-2*ze*om*vb)*DT; lb+=vb*DT; LA[i]=la; LB[i]=lb
E0,E1=-170.,1250.; G=lambda x,a:np.where(x<a,(x-E0)*(E1-a),(a-E0)*(E1-x))/((E1-E0)**2/4)
def wire(x,t):
    i=int(t/DT)%NN; a,_=ax(t); return WY+24*(LA[i]*G(x,a)+LB[i]*G(x,XB))+10*(1-((x-540)/710)**2)
def pulse(t,a,b,c,d): return float(sm(a,b,t)*(1-sm(c,d,t)))
def draw(F,bd,x,y,e,lean,sy,sxx,wing,tail,after):
    x0,x1,y0,y1=int(x-260),int(x+260),int(y-420),int(y+130); x0=max(0,x0); x1=min(W,x1)
    Y_,X_=np.mgrid[y0:y1,x0:x1].astype(np.float32); ry=(Y_-y)/K; rx=(X_-x)/K; up=np.clip(-ry/500,0,1.1)
    ry=np.where(ry<0,ry/sy,ry); th=np.radians(lean)*up**1.0; c,s=np.cos(th),np.sin(th)
    mx=c*rx+s*ry; my=-s*rx+c*ry
    f=1+sxx*np.sin(np.pi*np.clip(-my/520,0,1)); mx=mx/f
    b=np.radians(tail)*sm(10,60,my); mx=mx*np.cos(b)+my*np.sin(b)
    if wing: g=sm(95,150,np.abs(mx))*np.exp(-((my+190)/150)**2); mx=mx-np.sign(mx)*wing*g; my=my+wing*.6*g
    q=cv2.remap(bd.tex(e),(mx+bd.cx).astype(np.float32),(my+bd.fy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    a=q[...,3:]/255; F[y0:y1,x0:x1]=F[y0:y1,x0:x1]*(1-a)+q[...,:3]*a
    tm=cv2.remap(bd.toe*bd.dark,(mx+bd.cx).astype(np.float32),(my+bd.fy).astype(np.float32),cv2.INTER_LINEAR)[...,None]*a
    after.append((y0,y1,x0,x1,q[...,:3],tm))
rng=np.random.default_rng(2); gr=cv2.GaussianBlur(rng.normal(size=(400,W)).astype(np.float32),(0,0),2.2); gr/=np.abs(gr).max()
def frame(t):
    t=t%DUR; p=TAU*t/DUR; F=base.copy(); after=[]
    x,s=ax(t); wa=float(wire(np.array([x]),t)[0]); wb=float(wire(np.array([XB]),t)[0])
    near=pulse(t,3.9,4.8,8.5,9.15); br=math.sin(4*p)
    # blue bird
    global _y
    lift=0; st=0; wing=0; tl=1.5*math.sin(3*p)
    for t0,a_,b_ in HOPS:
        st-=.075*pulse(t,t0-.26,t0-.07,t0-.04,t0+.05); u=t-t0-TH_
        if u>0: st-=.095*math.sin(min(u/.09,1)*math.pi/2)*math.exp(-u/.16)*math.cos(11*u)
        if 0<=t-t0<TH_:
            z=(t-t0)/TH_; xb_=XA0+(XA1-XA0)*b_/3; yb=float(wire(np.array([xb_]),t0+TH_+1e-6)[0]); i0=float(wire(np.array([ax(t0-1e-6)[0]]),t0-1e-6)[0])
            wa=i0*(1-z)+yb*z-58*4*z*(1-z)
            st+=.05*math.sin(math.pi*z); wing=16*math.sin(math.pi*z)*(.7+.3*math.sin(TAU*9*t)); tl+=9*math.sin(math.pi*z)*(1 if b_>a_ else -1)
        if u>0: 
            k_=math.exp(-u/.10); 
    peek=pulse(t,.35,.65,.8,1.0)+pulse(t,1.55,1.7,1.8,1.95)+pulse(t,2.5,2.7,2.8,2.95)
    e=max(pulse(t,.12,.19,.22,.31),pulse(t,3.6,3.67,3.7,3.79),pulse(t,5.5,5.95,8.0,8.35),pulse(t,9.75,9.81,9.84,9.92),pulse(t,11.5,11.57,11.6,11.69))
    la_=5*peek+10.5*near+.9*near*br
    # rosy bird: sunk and still, then notices, then leans back in
    notice=pulse(t,2.45,2.75,10.2,11.4); shake=pulse(t,3.44,3.5,3.7,4.0)
    lb_=-4*pulse(t,2.45,2.75,3.0,3.4)-9.5*pulse(t,4.6,5.5,8.4,9.0)-.8*near*br+1.7*shake*math.sin(TAU*8*t)+3.0*pulse(t,-.4,.0,1.2,2.4)*0
    sb=.965+.055*notice+.008*math.sin(3*p)*(1-near)+.010*br*near
    eb=max(pulse(t,1.48,1.55,1.58,1.66),pulse(t,2.75,2.81,2.84,2.93),pulse(t,5.1,5.7,8.2,8.6),pulse(t,10.7,10.8,10.9,11.05))
    draw(F,B,XB,wb,eb,lb_,sb,.02*(1-notice)+.035*near+.010*br*near+.03*shake,3*shake,1.2*math.sin(3*p+1)-2*near,after)
    _y=(x,wa,1+st)
    draw(F,A,x,wa,e,la_,1+st+.006*br,-.5*st+.025*near+.008*br*near,wing,tl+2*near,after)
    # the wire passes over the tails, and the toes close over the wire
    KK=4; Y0_=1000; im=np.zeros((230*KK,W*KK),np.uint8); xs=np.linspace(-10,W+10,200); ys=wire(xs,t)
    pts=np.round(np.stack([xs,ys-Y0_],1)*KK).astype(np.int32); cv2.polylines(im,[pts],False,255,int(5.2*KK),cv2.LINE_AA)
    hi=np.zeros_like(im); cv2.polylines(hi,[pts-[0,int(1.3*KK)]],False,255,int(1.2*KK),cv2.LINE_AA)
    r=lambda z:cv2.resize(z,(W,230),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255
    im,hi=r(im),r(hi); col=np.array((92,78,70),np.float32)*(1+.35*gr[:230,:,None]); col=col*(1-.45*hi)+np.array((168,150,136),np.float32)*.45*hi
    F[Y0_:Y0_+230]=F[Y0_:Y0_+230]*(1-.92*im)+col*.92*im
    for y0,y1,x0,x1,q,tm in after: F[y0:y1,x0:x1]=F[y0:y1,x0:x1]*(1-tm)+q*tm
    return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    m=sys.argv[1]
    if m=="loopcheck": print(float(np.abs(frame(0).astype(np.float32)-frame(DUR)).mean()),"step",float(np.abs(frame(0).astype(np.float32)-frame(DUR-1/30)).mean()),"L",LA.min(),LA.max(),"XA1",XA1,file=sys.stderr)
    elif m=="preview":
        Image.fromarray(np.hstack([frame(0.5),frame(6.8)])).save("/home/claude/wc/two_prev.png")
        Y=[]
        for i in range(360): frame(i/30); Y.append(_y)
        Y=np.array(Y+Y[:2]); D=np.diff(Y,axis=0); print("max px/frame x,y:",np.abs(D[:,0]).max().round(1),np.abs(D[:,1]).max().round(1),"max squash step",np.abs(D[:,2]).max().round(3),"y range",Y[:,1].min().round(),Y[:,1].max().round())
        print("landing y:",Y[41:54,1].round(1).tolist())
        z=[cv2.resize(frame(x)[640:1240],None,fx=.62,fy=.62,interpolation=cv2.INTER_AREA) for x in (1.2,1.5,2.95,3.45,4.7,9.5)]
        Image.fromarray(np.vstack([np.hstack(z[i:i+2]) for i in range(0,6,2)])).save("/home/claude/wc/two_seq.png")
        Image.fromarray(np.hstack([frame(6.8)[700:1180,440:940]])).resize((1000,960),Image.LANCZOS).save("/home/claude/wc/two_z.png")
    elif m=="render":
        for i in range(int(DUR*FPS)): sys.stdout.buffer.write(frame(i/FPS).tobytes())

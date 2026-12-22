import sys
exec(open("wc_cat_still.py").read().split('if __name__')[0])
base=np.clip(STILL,0,255).astype(np.float32)
KT,LD,ST=[np.load(f"/home/claude/wc/cat_{n}.npy") for n in "KLS"]
k=.62; CX=502.0; GND=1262.0
SX=lambda x:CX+(x-1147)*k; SY=lambda y:GND+(y-850)*k          # stove
KB=SY(658); KX=lambda x:CX+(x-400)*k; KY=lambda y:KB+(y-868)*k # kettle at rest
def pulse(t,a,b,c,d): return float(sm(a,b,t)*(1-sm(c,d,t)))
TB=6.2
def press(t): return float(sm(1.0,6.0,t)**1.4*(1-sm(TB,TB+.22,t)))
def fire(t): return .22+.78*float(sm(.6,4.6,t)*(1-sm(6.3,8.3,t)))
def over(F,q,y0,x0):
    a=q[...,3:]/255; h,w=a.shape[:2]; F[y0:y0+h,x0:x0+w]=F[y0:y0+h,x0:x0+w]*(1-a)+q[...,:3]*a
W0,W1,H0,H1=240,830,600,1300
YY,XX=np.mgrid[H0:H1,W0:W1].astype(np.float32)
sv=cv2.remap(ST,((XX-CX)/k+1147-890).astype(np.float32),((YY-GND)/k+850-555).astype(np.float32),cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
sx_=(XX-CX)/k; sy_=(YY-GND)/k+850
front=sm(-1.5,1.5,sy_-(626+37*np.sqrt(np.clip(1-(sx_/198)**2,0,1))))*(np.abs(sx_)<205); front=np.maximum(front,(np.abs(sx_)>=205)*1.)*(sy_<712)
svf=sv.copy(); svf[...,3]*=front
shad=np.exp(-(np.abs((XX-CX-6)/178)**3+((YY-GND+1)/9)**2))[...,None]*.34*np.array((.62,.68,.78),np.float32)
BG=base.copy(); BG[H0:H1,W0:W1]*=1-shad; over(BG,sv,H0,W0)
STM=np.load("/home/claude/wc/cat_steam.npy",mmap_mode="r"); X0S,Y0S,SW,SH=280,560,396,200
rng=np.random.default_rng(8); g_=cv2.GaussianBlur(rng.normal(size=(SH*2,SW*2)).astype(np.float32),(0,0),1.6); g_/=g_.std()
def steam(t):
    d=cv2.resize(cv2.GaussianBlur(np.asarray(STM[int(round(t*30))%360],np.float32),(0,0),.9),(SW*2,SH*2),interpolation=cv2.INTER_CUBIC); d=np.maximum(d,0)
    gx=cv2.Sobel(cv2.GaussianBlur(d,(0,0),3),cv2.CV_32F,1,0,scale=.125); gy=cv2.Sobel(cv2.GaussianBlur(d,(0,0),3),cv2.CV_32F,0,1,scale=.125)
    a=1-np.exp(-2.4*d*(1+.10*g_)); lit=np.clip((.56+6*(gx*.6+gy*.8)-.08*d),0,1)          # light from the upper left
    return .86*a,lit
def lay(F,s,mask,m=1.):
    a,l=s; a=(a*mask*m)[...,None]; l=l[...,None]; sub=F[Y0S:Y0S+SH*2,X0S:X0S+SW*2]
    c=np.array((172,193,203),np.float32)*(1-l)+np.array((246,249,247),np.float32)*l; F[Y0S:Y0S+SH*2,X0S:X0S+SW*2]=sub*(1-a)+c*a
yS,xS=np.mgrid[Y0S:Y0S+SH*2,X0S:X0S+SW*2].astype(np.float32)
FL=[(-146,.62,3,.3),(-108,.9,4,1.9),(-68,.8,3,4.1),(-30,1.1,5,2.7),(12,.92,4,.9),(50,1.15,3,5.2),(90,.85,5,3.3),(124,.95,4,1.2),(152,.6,3,4.6)]
def flames(F,t):
    f=fire(t); K=4; x0,y0,w,h=300,1050,410,110; L=[np.zeros((h*K,w*K),np.uint8) for _ in range(3)]
    for xx,sc,n,ph in FL:
        p=TAU*t/DUR; hh=(15+44*f)*sc*(1+.20*math.sin(n*5*p+ph)+.12*math.sin(n*11*p+2*ph)); ln=(3+8*f)*math.sin(n*6*p+ph*3); bx=SX(1147+xx*1.12); by=SY(626+37*math.sqrt(max(0,1-(xx*1.12/198)**2)))+7
        for j,(a,b) in enumerate(((1,1),(.66,.66),(.9,.30))):
            l=[];r=[]
            for i in range(25):
                s=i/24; hw=(8+4*f)*a*(math.sin(math.pi*(.20+.80*s)**.62)**1.15 if s<1 else 0); cx=bx+ln*s**1.6*b+2.2*f*math.sin(5*s-n*9*p+ph)*s; y=by-hh*b*s
                l.append(((cx-hw-x0)*K,(y-y0)*K)); r.append(((cx+hw-x0)*K,(y-y0)*K))
            cv2.fillPoly(L[j],[np.round(np.array(l+r[::-1])).astype(np.int32)],255,cv2.LINE_AA)
    s=F[y0:y0+h,x0:x0+w]
    for z,c,al in zip(L,((240,146,58),(252,206,104),(110,150,190)),(.74,.80,.45)):
        a=cv2.GaussianBlur(cv2.resize(z,(w,h),interpolation=cv2.INTER_AREA),(0,0),1.3).astype(np.float32)[...,None]/255*al; s=s*(1-a)+np.array(c,np.float32)*a
    F[y0:y0+h,x0:x0+w]=s
def frame(t):
    t=t%DUR; p=TAU*t/DUR; F=BG.copy(); P=press(t); f=fire(t)
    hold=1-.85*pulse(t,5.93,5.99,TB,TB+.02); wv=P*hold
    post=t-TB; rel=pulse(t,TB,TB+.1,7.5,8.9)
    # body: tips from side to side, swells, then sinks with a sigh
    rot=1.35*wv*math.sin(TAU*7*t)+.5*wv*math.sin(TAU*11*t+1)+.35*rel*math.sin(TAU*9*t)
    jx=1.6*wv*math.sin(TAU*9*t+.6); sw=.055*P+.004*math.sin(4*p)
    sy=.035*P+(-.075*math.exp(-post/.30)*math.cos(9*post) if 0<post<2.5 else 0)-.022*pulse(t,7.6,8.7,9.2,10.8)+.004*math.sin(4*p)
    sw-=(.035*math.exp(-post/.30)*math.cos(9*post) if 0<post<2.5 else 0)-.014*pulse(t,7.6,8.7,9.2,10.8)
    th=math.radians(rot); c,s=math.cos(th),math.sin(th)
    px=CX+math.copysign(95,rot)*min(1,abs(rot)/.3); rx,ry=XX-px-jx,YY-KB
    ux=c*rx+s*ry+px-CX; uy=(-s*rx+c*ry)/k; uy=np.where(uy<0,uy/(1+sy*sm(0,60,-uy)),uy)
    bul=1+sw*np.sin(np.pi*np.clip((-uy)/430,0,1)); sxp=ux/k/bul; syp=uy+868
    hs=np.radians(1.5*wv*math.sin(TAU*7*t-1.1))*np.clip((455-syp)/340,0,1); dx=sxp; sxp=sxp+hs*(syp-455)*-1*0+hs*np.clip(455-syp,0,400)
    q=cv2.remap(KT,(sxp+400-120).astype(np.float32),(syp-80).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    warm=np.exp(-((YY-KB)/46)**2)*(.10+.20*f)*(1+.12*math.sin(TAU*5*t)); q[...,:3]=q[...,:3]*(1+warm[...,None]*np.array((.75,.18,-.35),np.float32)); q[...,:3]=np.clip(q[...,:3],0,255)
    over(F,q,H0,W0); flames(F,t); over(F,svf,H0,W0)
    # lid
    up=0.; tl=0.
    up+=8.5*wv*abs(math.sin(TAU*4.5*t))+3*wv*abs(math.sin(TAU*7*t+1)); tl+=4.6*wv*math.sin(TAU*4.5*t+.4)
    if post>0:
        h_=50*float(sm(0,.13,post))*(1-float(sm(1.35,2.45,post)))*(1+.10*math.sin(TAU*2.6*post)); up+=h_; tl+=(h_/50)*5.5*math.sin(TAU*1.7*post+.3)
        v=post-2.45
        for a,b,hh in ((0,.17,6),(.17,.29,2.6)):
            if a<v<b: z=(v-a)/(b-a); up+=hh*4*z*(1-z); tl+=(1.6 if a==0 else -.8)*4*z*(1-z)
    def fwd(x,y):   # where a kettle point ends up on screen
        uy=(y-868)*k*(1+sy); ux=(x-400)*k; dx=ux-(px-CX); return px+jx+c*dx-s*uy, KB+s*dx+c*uy
    lx,ly=fwd(402,462); a=math.radians(tl)+th; c2,s2=math.cos(a),math.sin(a); rx,ry=XX-lx,YY-(ly-up)
    qx=(c2*rx+s2*ry)/k+1155-960; qy=(-s2*rx+c2*ry)/k+378-185
    l=cv2.remap(LD,qx.astype(np.float32),qy.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    st=steam(t); lf=1-sm(KX(655),KX(690),xS)
    rim=KY(431)+30*k*np.sqrt(np.clip(1-((xS-KX(402))/(160*k))**2,0,1)); ed_=sm(150*k,176*k,np.abs(xS-KX(402))); inside=(1-sm(-6,2,yS-rim))*(1-ed_)+(1-sm(-26,34,yS-KY(431)))*ed_
    lay(F,st,inside*lf); over(F,l,H0,W0); lay(F,st,inside*lf,.42)
    lay(F,st,(1-sm(-4,8,yS-KY(446)))*(1-lf))
    return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    m=sys.argv[1]
    if m=="loopcheck": print(float(np.abs(frame(0).astype(np.float32)-frame(DUR)).mean()),"step",float(np.abs(frame(0).astype(np.float32)-frame(DUR-1/30)).mean()),"grip top",KY(100),file=sys.stderr)
    elif m=="preview":
        Image.fromarray(np.hstack([frame(0.1),frame(6.9)])).save("/home/claude/wc/cat_prev.png")
        z=[cv2.resize(frame(x)[570:1300,230:850],None,fx=.75,fy=.75,interpolation=cv2.INTER_AREA) for x in (5.7,6.4,6.8,7.6,8.6,9.8)]
        Image.fromarray(np.vstack([np.hstack(z[:3]),np.hstack(z[3:])])).save("/home/claude/wc/cat_seq.png")
    elif m=="render":
        for i in range(int(DUR*FPS)): sys.stdout.buffer.write(frame(i/FPS).tobytes())

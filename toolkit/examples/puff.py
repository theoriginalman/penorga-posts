import sys; sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
# "I had the whole argument ready. Then you just said sorry.": a pufferfish blows itself up for a fight, gets a small nudge, and lets it all go
OUT="argument-pufferfish"; X_,Y_=64,548; PW,PH=952,635; CW,CH=1536,1024; f32=np.float32
def page():
    im=Image.new("RGB",(W,H),(250,247,240)); d=ImageDraw.Draw(im); k=(30,29,28)
    for i,l in enumerate(["I had the whole argument ready.","Then you just said sorry."]): d.text((540,278+i*68),l,font=F("Regular",54),fill=k,anchor="ms",features=["-liga"])
    a=Image.open(HERE+"/logo.png").getchannel("A").point([max(0,min(255,int((i-45)*255/190))) for i in range(256)]); a=a.crop(a.getbbox()); im.paste(Image.new("RGB",a.size,k),((W-a.width)//2,1240),a); return np.asarray(im).copy()
P=page(); SEA=np.asarray(Image.open("sea_raw.png").convert("RGB"),f32); PT=dict(np.load("parts.npz")); rng=np.random.default_rng(11)
yy,xx=np.mgrid[0:CH,0:CW].astype(f32)
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
k1=lambda x,y:(440+x/3,260+y/3); k2=lambda x,y:(20+x/2.2,140+y/2.2); k3=lambda x,y:(900+x/2.2,360+y/2.2)
KB_=1.38; b2a=lambda p:(840-(p[0]-920)*KB_,432+(p[1]-480)*KB_)       # the calm fish's outline, turned to face right, is the shape the angry one goes back to
# ---------------------------------------------------------------- matching points, blown up (src) and calm (dst)
def outline(q): c,_=cv2.findContours((q[...,3]>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); return max(c,key=len)[:,0].astype(float)
CA_,CB_=outline(PT["Ab"]),outline(PT["Bb"])
def seg(C,a,b,n,up):       # n+1 points along the outline from a to b, the way that stays above (or below) the other
    i,j=[int(np.argmin(((C-np.array(p))**2).sum(1))) for p in (a,b)]; N=len(C); f=C[np.arange(i,i+((j-i)%N)+1)%N]; g=C[np.arange(i,i-((i-j)%N)-1,-1)%N]
    c=f if (f[:,1].mean()<g[:,1].mean())==up else g; s=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(c,axis=0).T))]); u=np.linspace(0,s[-1],n+1); return np.stack([np.interp(u,s,c[:,0]),np.interp(u,s,c[:,1])],1)
LA=dict(lu=k1(1150,365),br=k1(1076,190),df=(331,204),db=(268,277),pt=(160,358),pb=(163,452),ab=(215,551),af=(261,633),ch=k1(1126,570))
LB=dict(lu=k3(62,218),br=k3(122,160),df=k3(835,120),db=k3(942,174),pt=k3(1120,198),pb=k3(1112,320),ab=k3(970,345),af=k3(860,390),ch=k3(82,312))
SRC=[];DST=[];CONT=[]
for a,b,n,up in (("lu","br",2,1),("br","df",8,1),("df","db",2,1),("db","pt",3,1),("ch","af",9,0),("af","ab",2,0),("ab","pb",3,0)):
    p,q=seg(CA_,LA[a],LA[b],n,bool(up)),seg(CB_,LB[a],LB[b],n,bool(up)); SRC+=list(p); DST+=[b2a(v) for v in q]
for a,b in ((k1(1180,395),k3(45,236)),(k1(1130,455),k3(80,268)),(k1(1178,490),k3(52,288)),(k1(1115,520),k3(84,296))): SRC.append(a); DST.append(b2a(b))
EA=np.array(k1(945,222)); EBa=np.array(b2a(k3(208,203))); EB=np.array(k3(208,203))
for th in np.arange(8)*TAU/8: o=np.array((math.cos(th),math.sin(th)))*36; SRC.append(EA+o); DST.append(EBa+o)
SRC.append(EA); DST.append(EBa); _c,_s=math.cos(-.24),math.sin(-.24)
for i,p_ in enumerate(SRC):      # brow and forehead travel with the eye, so the profile stays clean
    o=np.array(p_)-EA; w_=1-float(sm(58,84,math.hypot(*o)))
    if w_>0 and not (o[1]>30 and o[0]>30): DST[i]=np.array(DST[i])*(1-w_)+w_*(EBa+(_c*o[0]-_s*o[1],_s*o[0]+_c*o[1]))
SKA=np.array(k1(505,470)); SKBa=np.array(b2a(k3(458,285)))
for o in ((0,0),(26,-30),(26,30),(-4,-42),(-4,42)): SRC.append(SKA+o); DST.append(SKBa+np.array(o)*(1,.8))
SRC,DST=np.array(SRC,float),np.array(DST,float); _,iu=np.unique(np.round(SRC).astype(int),axis=0,return_index=True); SRC,DST=SRC[iu],DST[iu]; BELLY=sm(330,560,SRC[:,1])
def tps(a,b,q,lam=.02):        # smooth map taking points a to b, read at q
    U=lambda r2:r2*np.log(r2+1e-9)*.5; s=300.; a_,q_=a/s,q/s; n=len(a_); K=U(((a_[:,None]-a_[None])**2).sum(2))+lam*np.eye(n)*.05; Pm=np.hstack([np.ones((n,1)),a_]); L=np.zeros((n+3,n+3)); L[:n,:n]=K; L[:n,n:]=Pm; L[n:,:n]=Pm.T
    w=np.linalg.solve(L,np.vstack([b-a,np.zeros((3,2))])); out=np.empty_like(q)
    for i in range(0,len(q),4000): z=q_[i:i+4000]; out[i:i+4000]=U(((z[:,None]-a_[None])**2).sum(2))@w[:n]+w[n]+z@w[n+1:]
    return q+out
def pins(sb,sk): s=(sb*BELLY+sk*(1-BELLY))[:,None]; return DST+(SRC-DST)*s        # sb belly, sk back: 0 calm, 1 full
# ---------------------------------------------------------------- spines
SPN=[]; cx,cy,RR=505.,455.,306.; bod=PT["Ab"][...,3]; pecm=cv2.dilate((PT["Ap"][...,3]>.1).astype(np.uint8),np.ones((13,13),np.uint8))
def okp(x,y): return np.hypot(x+(x-505)*.16-EA[0],y+(y-455)*.16-EA[1])>54 and np.hypot(x-EA[0],y-EA[1])>62 and np.hypot(x-825,y-410)>62 and x>232 and not pecm[int(y),int(x)] and np.hypot(x-SKA[0]-10,y-SKA[1])>36
pts=[]
for _ in range(9000):
    r=RR*.93*math.sin(rng.uniform(0,math.pi/2)); th=rng.uniform(0,TAU); x,y=cx+r*math.cos(th),cy+r*math.sin(th); nz=math.sqrt(max(.02,1-(r/RR)**2)); 
    if not(0<=int(y)<CH and bod[int(y),int(x)]>.9 and okp(x,y)): continue
    if all(((x-a)**2+(y-b)**2)+((nz-c)*RR)**2>50**2 for a,b,c in pts): pts.append((x,y,nz))
for x,y,nz in pts: SPN.append((x,y,(x-cx)/RR,(y-cy)/RR,nz,rng.uniform(.88,1.12),rng.uniform(0,1),0))
s=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(CA_,axis=0).T))]); sC=cv2.GaussianBlur(np.concatenate([CA_[-40:],CA_,CA_[:40]]).astype(f32),(1,0),0,sigmaX=.1,sigmaY=14)[40:-40] if False else CA_
for u in np.arange(0,s[-1],33.):
    i=int(np.searchsorted(s,u)); x,y=CA_[min(i,len(CA_)-1)]; a,b=CA_[(i-14)%len(CA_)],CA_[(i+14)%len(CA_)]; n=np.array((b[1]-a[1],-(b[0]-a[0]))); n/=np.hypot(*n)+1e-9; n=n if n@np.array((x-cx,y-cy))>0 else -n
    if okp(x,y) and x>215 and not (225<x<336 and y<290) and not (y>540 and x<270): SPN.append((x-n[0]*3,y-n[1]*3,n[0],n[1],0.,rng.uniform(.9,1.1),rng.uniform(0,1),1))
SPN=np.array(SPN); print(len(SPN),"spines") if __name__=="__main__" else 0
def spines(sb,sk,er,t):        # premultiplied layers in the fish's own space: far ones, near ones, and their shadow
    K=3; x0,y0,w,h=130,60,800,800; base=tps(SRC,pins(sb,sk),SPN[:,:2]); far=np.zeros((h*K,w*K,4),np.uint8); near=far.copy(); sh=np.zeros((h,w),np.uint8); order=np.argsort(SPN[:,4])
    for i in order:
        x,y,nx,ny,nz,l,ph,ed=SPN[i]; f=float(np.clip(er*1.35-ph*.35,0,1.12)); 
        if f<=.03: continue
        L=54*l*(.12+.88*f); a=np.array((nx,ny)); tail=np.array((-1.,.12*np.sign(ny))); g=min(1,f); v=a*L*g+tail*L*.55*(1-g)*(1 if nz>.05 else .5); m=np.hypot(*v)+1e-6; bx,by=base[i]; w0=5.0*(.30+.70*g)
        if m<3: continue
        n=np.array((-v[1],v[0]))/m; n=n if n@np.array((-.6,-.8))>0 else -n; o=near if not ed else far; tip=np.array((bx,by))+v; p=lambda q:np.round(((q[0]-x0)*K,(q[1]-y0)*K)).astype(np.int32)
        lit=.76+.28*np.clip((-.45*nx-.62*ny+.55*nz+.35),0,1); A_=int(255*min(1,f*1.5)); lit*=.62+.38*g
        for u0,u1,c0 in ((0,.4,.80),(.4,.75,.93),(.75,1.,1.06)):
            q0,q1=np.array((bx,by))+v*u0,np.array((bx,by))+v*u1; a0,a1=w0*(1-u0*.93),w0*(1-u1*.93); c=np.array((250,218,160.))*c0*lit
            for sg,dk in ((1,1.),(-1,.70)): cv2.fillPoly(o,[np.array([p(q0),p(q0+n*a0*sg),p(q1+n*a1*sg),p(q1)])],[int(min(255,z)*A_/255) for z in c*dk]+[A_],cv2.LINE_AA)
        if not ed: cv2.line(sh,tuple(int(z) for z in (bx-x0+4,by-y0+5)),tuple(int(z) for z in (bx-x0+4+v[0]*.75+5,by-y0+5+v[1]*.75+9)),int(150*g),6,cv2.LINE_AA)
    f=lambda q:cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA).astype(f32)/255
    def pm(q): q=f(q); a=q[...,3:]; q[...,:3]=np.where(a>0,q[...,:3]*255,0); return q      # colours were drawn on black, so they are already premultiplied by coverage
    return pm(far),pm(near),cv2.GaussianBlur(sh.astype(f32)/255,(0,0),3.2),(x0,y0)
# ---------------------------------------------------------------- pieces
def samp(q,u,v): return cv2.remap(q,u.astype(f32),v.astype(f32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
PM={k:np.dstack([v[...,:3]*v[...,3:],v[...,3]]).astype(f32) for k,v in PT.items()}; ABL=cv2.GaussianBlur(PM["Ab"],(0,0),sigmaX=.4,sigmaY=1.3)
def ov(F,q): F[:]=F*(1-q[...,3:])+q[...,:F.shape[2]]
def fin(q,u,v,piv,r0,r1,amp,ph,rot=0.,spread=1.,mid=0.,k=2.2,short=1.):       # rays swing about a hidden point, tips following the root
    dx,dy=u-piv[0],v-piv[1]; r=np.hypot(dx,dy); th=np.arctan2(dy,dx); g=np.clip((r-r0)/(r1-r0),0,1.3); dth=np.angle(np.exp(1j*(th-mid)))
    th2=mid+(dth-rot*sm(0,.6,g))/(1+(spread-1)*sm(0,.5,g))+amp*g*np.sin(ph-k*g-1.6*dth); r2=r0+(r-r0)/short; r2=np.where(r>r0,r2,r); return samp(q,piv[0]+r2*np.cos(th2),piv[1]+r2*np.sin(th2))
def eyewarp(u,v,c,sc,look,shut):      # source coordinates near an eye: the pupil looks about, the ring of skin closes like a real puffer's
    dx,dy=(u-c[0])/sc,(v-c[1])/sc; r=np.hypot(dx,dy)+1e-6; ri,ro=29.5,46.; op=ri*(1-shut)
    inside=r<op; r2=np.where(r<op,r,ri+(r-op)*(ro-ri)/max(ro-op,1e-3)); r2=np.where(r>ro,r,r2); f=r2/r; dx2,dy2=dx*f,dy*f
    w=(1-sm(17,28,r2))*inside; dx2=dx2-look[0]*w; dy2=dy2-look[1]*w
    lk=np.where(r<ro+2,1,0); return np.where(lk>0,c[0]+dx2*sc,u),np.where(lk>0,c[1]+dy2*sc,v),np.where(r<op,0,np.clip(1-(r-op)/7,0,1))*(shut>.02)*min(1,shut*4)*.55
# ---------------------------------------------------------------- timing
gulp=lambda t:.30*float(sm(1.15,1.62,t))+.34*float(sm(1.95,2.45,t))+.36*float(sm(2.75,3.2,t))
def ring(t,t0,f,d,a): u=t-t0; return a*math.exp(-u/d)*math.sin(TAU*f*u) if u>0 else 0.
def size(t):
    s=gulp(t)+ring(t,1.6,2.2,.16,.035)+ring(t,2.42,2.2,.16,.04)+ring(t,3.17,2.4,.24,.05); go=lambda a,b:float(sm(a,b,t))
    let=.16*go(7.25,7.75)+.50*go(7.65,9.35)+.34*go(8.7,10.55); s=s-let; return s+.012*math.sin(TAU*4*t/DUR)*(1-.6*s)
def erect(t): return float(sm(1.35,3.15,t))**1.3*(1+.0)+.10*pulse(t,3.1,3.28,3.35,3.7) if t<7.0 else 1-float(sm(7.05,8.35,t))
SA=.80; SB=.80*KB_/1.38*1.08
def poseA(t):       # where the body's middle sits, and its tilt
    p=TAU*t/DUR; s=size(t); x=key(t,[(0,470),(1.1,470),(3.3,452),(5.9,452),(6.75,452),(7.0,444),(7.6,452),(10.4,474),(12,470)]); y=key(t,[(0,482),(1.1,486),(3.3,452),(6.6,456),(8.0,461),(10.4,494),(12,482)])
    x+=3*math.sin(2*p); y+=5*math.sin(3*p+.6)*(1-.4*s); x+=1.5*math.sin(TAU*7.5*t)*pulse(t,3.3,3.7,4.9,5.4); r=key(t,[(0,.0),(1.0,.02),(1.35,-.05),(1.9,.0),(2.2,-.05),(2.7,0),(3.1,-.085),(5.8,-.07),(6.8,-.05),(7.3,-.03),(9.3,.055),(10.8,.03),(12,0)])+.012*math.sin(2*p+1); return x,y,r
def noseA(t): x,y,r=poseA(t); q=pins(size(t),size(t)); i=IN; v=(q[i]-(505,455))*SA; c,z=math.cos(r),math.sin(r); return x+c*v[0]-z*v[1],y+z*v[0]+c*v[1]
IN=int(np.argmin(((SRC-np.array(k1(1130,455)))**2).sum(1))); NB=np.array(k3(42,262))      # mouths
def poseB(t):      # nose position and tilt
    p=TAU*t/DUR; nx,ny=noseA(t); near=float(sm(5.75,6.85,t)*(1-sm(10.35,11.9,t))); far=key(t,[(0,892),(1.1,892),(2.6,905),(3.3,948),(4.6,944),(5.75,930),(12,892)]); fy=key(t,[(0,500),(2.6,496),(3.3,504),(4.5,500),(5.3,528),(5.9,522),(6.8,500),(10.4,500),(12,500)])+6*math.sin(2*p+2.2)*(1-near)
    x=far+(nx+13-far)*near; y=fy+(ny+3-fy)*near; r=key(t,[(0,0),(2.6,.02),(3.2,-.07),(4.4,-.03),(4.95,.02),(5.45,-.25),(5.95,-.24),(6.8,-.03),(7.6,.02),(9.4,.05),(10.6,.03),(12,0)])+.014*math.sin(3*p); return x,y,r      # minus r: head down for a fish that faces left
def shutA(t):
    b=0
    for a,s_ in ((.55,.10),(11.3,.10)): b=max(b,math.exp(-((t-a)/s_)**4))
    return max(.97*b,.30*pulse(t,3.3,3.6,5.6,6.3),.66*pulse(t,7.7,8.6,10.2,10.9))
def shutB(t):
    b=0
    for a,s_ in ((2.0,.10),(4.5,.10),(11.0,.1)): b=max(b,math.exp(-((t-a)/s_)**4))
    return max(.97*b,.42*pulse(t,5.0,5.4,6.0,6.5),.62*pulse(t,6.7,7.2,9.9,10.6))
# ---------------------------------------------------------------- light
LM=np.clip(1.06-.30*np.clip((xx-380)/1100,0,1)-.10*np.clip((yy-300)/600,0,1),0,2)[...,None]; TE=np.array((6,46,52),f32)
def lightup(q,fog=.07): return np.dstack([(q[...,:3]*np.array((.90,.93,.90),f32)*LM*.94)*(1-fog)+TE*fog*q[...,3:],q[...,3:]]).astype(f32)
def fishA(F,t,dbg=False):
    s=size(t); x,y,r=poseA(t); er=erect(t); c,z=math.cos(r)/SA,math.sin(r)/SA; X,Y=xx-x,yy-y; U=505+c*X+z*Y; V=455-z*X+c*Y       # the fish's own space
    q=pins(s,s*.985+.0); op=ring(t,1.15,1.,.3,0)+8*(pulse(t,1.05,1.2,1.5,1.7)+pulse(t,1.85,2.0,2.3,2.5)+pulse(t,2.65,2.8,3.05,3.25))+9*pulse(t,7.35,7.7,9.6,10.3); q=q.copy(); 
    for i,p_ in enumerate(SRC):
        if np.hypot(p_[0]-833,p_[1]-391)<6: q[i,1]-=op*.45
        if np.hypot(p_[0]-833,p_[1]-423)<6: q[i,1]+=op*.55
    g=14; gx=np.arange(20,930,g,dtype=float); gy=np.arange(60,860,g,dtype=float); G=np.stack(np.meshgrid(gx,gy),2).reshape(-1,2); M=tps(q,SRC,G).reshape(len(gy),len(gx),2).astype(f32)
    mu=cv2.remap(M,((U-20)/g).astype(f32),((V-60)/g).astype(f32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); u,v=mu[...,0],mu[...,1]; ins=(U>40)&(U<900)&(V>70)&(V<840)
    look=(key(t,[(0,1),(1,2),(3.2,3.5),(4.8,3.5),(5.4,3),(6.8,3.5),(7.4,2),(8.5,0),(10.6,1),(12,1)]),key(t,[(0,0),(3.2,1.5),(5.2,4.5),(5.9,4.),(6.8,2),(8.4,1),(12,0)])); u2,v2,cr=eyewarp(u,v,EA,1.,look,shutA(t))
    body=samp(ABL if s<.5 else PM["Ab"],np.where(ins,u2,-9),v2); body[...,:3]*=(1-cr)[...,None]
    fw=lambda P_:tps(SRC,q,np.array(P_,float))
    # fins behind the body
    LY=np.zeros((CH,CW,4),f32); p=TAU*t/DUR; busy=pulse(t,.9,1.4,3.2,4.)
    def att(a,b,extra=0.):   # the fin rides on its two root points
        A_,B_=fw([a,b]); m0=(np.array(a)+b)/2; m1=(A_+B_)/2; an=math.atan2(*(B_-A_)[::-1])-math.atan2(b[1]-a[1],b[0]-a[0])+extra; c_,s_=math.cos(an),math.sin(an); dx,dy=U-m1[0],V-m1[1]; return m0[0]+c_*dx+s_*dy,m0[1]-s_*dx+c_*dy
    a_,b_=att(LA["pt"],LA["pb"]); ov(LY,fin(PM["At"],a_,b_,(196,408),52,160,.13,TAU*7*t/DUR,mid=math.pi,spread=.94+.05*math.sin(TAU*7*t/DUR+1),short=.95+.05*math.sin(TAU*7*t/DUR)))
    a_,b_=att(LA["df"],LA["db"]); ov(LY,fin(PM["Ad"],a_,b_,(345,285),58,150,.20,TAU*14*t/DUR,mid=math.atan2(-80,-95)))
    a_,b_=att(LA["ab"],LA["af"]); ov(LY,fin(PM["Aa"],a_,b_,(290,560),50,130,.20,TAU*14*t/DUR+1.3,mid=math.atan2(35,-100)))
    ub=np.where(ins,1,0); 
    if er>.01:
        far,near,sh,(x0,y0)=spines(s,s,er,t); ov(LY,samp(far,U-x0,V-y0)); shd=samp(np.dstack([sh]*4),U-x0,V-y0)[...,0]; body[...,:3]*=(1-.42*shd)[...,None]
    ov(LY,body)
    if er>.01: ov(LY,samp(near,U-x0,V-y0)*1.)
    # pectoral fin and its soft shadow
    S0=fw([SKA])[0]; du,dv=U-S0[0]+SKA[0],V-S0[1]+SKA[1]; ph=TAU*20*t/DUR; rt=.12*math.sin(ph*.5)*0+.22*s-.10; pf=fin(PM["Ap"],du,dv,SKA+np.array((4,0)),22,150,.17,ph,rot=0.,spread=.98+.05*math.sin(TAU*10*t/DUR),mid=math.atan2(-10,-100),short=.98+.03*math.cos(TAU*10*t/DUR))
    a=cv2.GaussianBlur(pf[...,3],(0,0),7); a=cv2.warpAffine(a,np.array([[1,0,7],[0,1,13]],f32),(CW,CH)); LY[...,:3]*=(1-.34*a*np.clip(body[...,3],0,1))[...,None]; ov(LY,pf); return LY
def fishB(t):
    x,y,r=poseB(t); p=TAU*t/DUR; c,z=math.cos(r)/SB,math.sin(r)/SB; X,Y=xx-x,yy-y; U=NB[0]+c*X+z*Y; V=NB[1]-z*X+c*Y; bend=np.clip((U-1130)/300,0,1.4); V=V-9*bend**2*math.sin(TAU*4*t/DUR+.5); br=1+.018*math.sin(TAU*5*t/DUR); V=478+(V-478)/br
    look=(key(t,[(0,-1),(1.2,-2),(2.6,-3),(4.6,-3),(5.3,-1),(5.9,-1),(6.8,-3),(9,-2),(12,-1)]),key(t,[(0,0),(2.8,-2),(4.6,-1),(5.2,5.5),(5.9,5.),(6.8,0),(12,0)])); u2,v2,cr=eyewarp(U,V,EB,.725,look,shutB(t))
    LY=np.zeros((CH,CW,4),f32)
    ov(LY,fin(PM["Bt"],U,V,(1382,476),34,115,.14,TAU*7*t/DUR+2,mid=0,spread=.94+.05*math.sin(TAU*7*t/DUR),short=.95+.05*math.sin(TAU*7*t/DUR+2)))
    ov(LY,fin(PM["Bd"],U,V,(1285,455),34,90,.20,TAU*15*t/DUR,mid=math.atan2(-55,45))); ov(LY,fin(PM["Ba"],U,V,(1285,505),30,85,.20,TAU*15*t/DUR+1,mid=math.atan2(35,45)))
    b=samp(PM["Bb"],u2,v2); b[...,:3]*=(1-cr)[...,None]; ov(LY,b)
    pf=fin(PM["Bp"],U,V,np.array(k3(462,288)),14,95,.17,TAU*21*t/DUR,spread=.90+.10*math.sin(TAU*10*t/DUR+1),mid=math.atan2(12,70),short=.93+.05*math.cos(TAU*10*t/DUR+1))
    a=cv2.GaussianBlur(pf[...,3],(0,0),5); a=cv2.warpAffine(a,np.array([[1,0,5],[0,1,9]],f32),(CW,CH)); LY[...,:3]*=(1-.30*a*np.clip(b[...,3],0,1))[...,None]; ov(LY,pf); return LY
# ---------------------------------------------------------------- bubbles: all the unsaid words
BUB=[]
for i in range(46):
    u=i/45; t0=7.42+2.55*u**1.05+rng.uniform(-.03,.03); BUB.append((t0,float(np.clip(rng.lognormal(1.75,.42),2.6,15))*(1-.35*u),rng.uniform(0,TAU),rng.uniform(-1,1),rng.uniform(.9,1.1)))
def bubbles(F,t):
    for t0,R,ph,w,sp in BUB:
        a=(t-t0)%DUR
        nx,ny=noseA(t0); v=(200+9*R)*sp; rise=v*(a-.16*(1-math.exp(-a/.16))); jet=34*(1-math.exp(-a/.18)); x=nx+10+jet*.35+w*16*(1-math.exp(-a/.7))+(3+R*.55)*math.sin(TAU*1.35*a+ph)*min(1,a*2)+16*a; y=ny+2-rise; g=R*(.35+.65*float(sm(0,.22,a)))*(1+.10*a)
        if y<-30: continue
        k=int(g+5); x0,y0=int(x)-k,int(y)-k; a0,a1,b0,b1=max(0,y0),min(CH,y0+2*k+1),max(0,x0),min(CW,x0+2*k+1)
        if a0>=a1 or b0>=b1: continue
        q=.93+.05*math.sin(TAU*2.4*a+ph); X,Y=(xx[a0:a1,b0:b1]-x)/g*q,(yy[a0:a1,b0:b1]-y)/g/q; r=np.hypot(X,Y); al=1-sm(1-1.2/g,1+.6/g,r); rim=np.clip(r,0,1)**5; lit=np.clip((-X*.55-Y*.8),-1,1); S_=F[a0:a1,b0:b1]
        # the view through a bubble, upside down and darker, a bright rim towards the light
        c=S_*(1-.28*al)[...,None]+(al*rim*(.30+.55*np.clip(lit,0,1)))[...,None]*np.array((150,205,205.))+(al*rim*np.clip(-lit,0,1)*.32)[...,None]*np.array((150,190,170.)); hl=np.exp(-(((X+.38)/.17)**2+((Y+.46)/.13)**2))*al; c=c+hl[...,None]*np.array((225,240,232.))*.9; F[a0:a1,b0:b1]=c
MOT=[(rng.uniform(0,CW),rng.uniform(40,760),rng.uniform(.8,1.9),rng.uniform(0,TAU),int(rng.integers(1,3)),rng.uniform(.10,.30)) for _ in range(46)]
def motes(F,t):       # specks in the water, all drifting the same slow way
    for x,y,r,ph,n,a in MOT:
        X=(x+CW*0+t/DUR*0+38*math.sin(TAU*t/DUR+ph)*.0)%CW; X=x+9*math.sin(TAU*n*t/DUR+ph); Y_2=y+7*math.sin(TAU*n*t/DUR+ph*1.7); i,j=int(X),int(Y_2)
        if 4<i<CW-5 and 4<j<CH-5: s=(slice(j-4,j+5),slice(i-4,i+5)); F[s]+=(np.exp(-((xx[s]-X)**2+(yy[s]-Y_2)**2)/(2*r*r))*a*(1.25-X/CW))[...,None]*np.array((120,165,160),f32)
def scene(t):
    p=TAU*t/DUR; F_=SEA.copy(); s=size(t); x,y,_=poseA(t); bx,by,_=poseB(t)
    for X0,W0,H0,a in ((x+150,250+70*s,30+13*s,.34+.20*s),(bx+330,230,24,.34)):       # shadows on the sand, away from the light
        g=np.exp(-(((xx-X0)/W0)**2+((yy-905)/H0)**2)**1.3)*a*sm(810,850,yy); F_*=(1-g)[...,None]
    motes(F_,t); B=lightup(fishB(t),.09); A=lightup(fishA(F_,t),.06); ov(F_,B); ov(F_,A); bubbles(F_,t); return F_
def frame(t):
    t=t%DUR; O=P.copy(); O[Y_:Y_+PH,X_:X_+PW]=np.clip(cv2.resize(255*(np.clip(scene(t)[40:1010,42:1496],0,255)/255)**.90,(PW,PH),interpolation=cv2.INTER_AREA)+.5,0,255).astype(np.uint8); return O
if __name__=="__main__":
    if sys.argv[1]=="p":
        T=[float(x) for x in sys.argv[2:]]; ims=[cv2.resize(frame(x)[548:1183,64:1016],(714,476),interpolation=cv2.INTER_AREA) for x in T]; Image.fromarray(np.vstack([np.hstack(ims[i:i+3]) for i in range(0,len(ims)//3*3,3)])).save("z.png")
    elif sys.argv[1]=="f": Image.fromarray(frame(float(sys.argv[2]))).save("still.png")

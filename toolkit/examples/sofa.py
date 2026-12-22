import sys; sys.path.insert(0,"../toolkit")
from base import *
raw=np.asarray(Image.open("sofa_raw.png").convert("RGB"),np.float32)
CAT=dict(sp=cutout(raw,(320,600,145,655),20),x0=320,y0=145,cx=458,fy=622,neck=(458,335),hw=(385,318),eyes=[(427.8,258.7,11.4,13.6,11.4),(488.7,258.7,11.4,13.6,11.4)],k=.68,ear=(222,196),cat=1)
DOG=dict(sp=cutout(raw,(860,1195,25,655),20),x0=860,y0=25,cx=1027,fy=626,neck=(1029,250),hw=(300,215),eyes=[(992.8,101.7,8.6,10.8,10.2),(1065.5,101.7,8.6,10.8,10.2)],k=.68,ear=(0,0),cat=0)
SO=cutout(raw,(25,1510,675,975),20)
B=quote_poster(["I asked for space.","He bought a bigger sofa."],None,y=300)
KS=1000/1458.; GND=1150.; SY=lambda y:GND+(y-961)*KS; SEAT=SY(828)
yy0,xx0=np.mgrid[0:H,0:W].astype(np.float32)
def key(t,ks):
    t=t%DUR
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
# lids in each animal's own colouring
for g,col in ((CAT,(190,177,159)),(DOG,(224,180,120))):
    a=g["sp"][...,3]; er=cv2.GaussianBlur(cv2.erode(a,np.ones((5,5),np.uint8)),(0,0),.8); yy=np.arange(a.shape[0],dtype=np.float32)+g["y0"]; w=sm(g["fy"]-75,g["fy"]-35,yy)[:,None]; g["sp"][...,3]=a*(1-w)+er*w
    b=np.clip(g["sp"][...,:3],0,255).astype(np.uint8); m=np.zeros(b.shape[:2],np.uint8)
    for x,y,r,rx,ry in g["eyes"]: cv2.ellipse(m,(int(x-g["x0"]),int(y-g["y0"])),(int(rx+3),int(ry+3)),0,0,360,255,-1)
    L=cv2.inpaint(b,m,6,cv2.INPAINT_TELEA).astype(np.float32); Yg,Xg=np.mgrid[0:b.shape[0],0:b.shape[1]].astype(np.float32); g["yy"],g["xx"]=Yg,Xg
    st=cv2.GaussianBlur(np.random.default_rng(6).normal(0,1,b.shape[:2]).astype(np.float32),(0,0),.8); st/=st.std(); lf=np.zeros_like(L)+np.array(col,np.float32); lit=np.zeros(b.shape[:2],np.float32); mm=lit.copy()
    for x,y,r,rx,ry in g["eyes"]:
        dx,dy=Xg-(x-g["x0"]),Yg-(y-g["y0"]); e=(dx/rx)**2+(dy/ry)**2; lit+=np.exp(-((dx/(rx*.65))**2+((dy+1)/(ry*.6))**2))*.08-.05*sm(.5,1.2,e); mm=np.maximum(mm,1-sm(.6,1.5,e))
    g["lid"]=np.clip(L*(1-mm[...,None])+(lf*(1+np.clip(lit,-.2,.2))[...,None]+st[...,None]*4)*mm[...,None],0,255)
def eyes(g,gx,gy,lid):
    q=g["sp"].copy()
    for x,y,r,rx,ry in g["eyes"]:
        x-=g["x0"]; y-=g["y0"]; s=(slice(int(y-20),int(y+20)),slice(int(x-24),int(x+24))); Xe,Ye=g["xx"][s]-x,g["yy"][s]-y
        e=(np.abs(Xe)/rx)**2.2+(np.abs(Ye)/ry)**2.0; op=1-sm(.88,1.08,e); wh=(222,226,196) if g["cat"] else (238,226,210)
        c=np.zeros(Xe.shape+(3,),np.float32)+np.array(wh,np.float32); c*=(1-.35*sm(2,-ry,Ye)-.22*sm(.45,1,e))[...,None]; X_,Y_=Xe-gx,Ye-gy; d=np.hypot(X_,Y_); ir=(1-sm(r-.8,r+.6,d))[...,None]
        br=np.array((158,176,98) if g["cat"] else (112,66,36),np.float32)*(.66+.45*sm(-7,8,Y_))[...,None]; br=br*(1-.6*sm(r-2.6,r-.5,d)[...,None])
        pd=np.hypot(X_/4.6,Y_/(7.2)) if g["cat"] else np.hypot(X_/5.0,Y_/5.0); pu=(1-sm(.86,1.08,pd))[...,None]; br=br*(1-pu)+np.array((24,24,26),np.float32)*pu; c=c*(1-ir)+br*ir
        h=(1-sm(.7,1.15,np.hypot((X_*.5+Xe*.5-2)/2.3,(Y_*.6+Ye*.4+4.2)/1.9)))[...,None]*.95; c=c*(1-h)+np.array((250,250,248),np.float32)*h; c*=(1-.5*sm(-ry+3.5,-ry-1,Ye))[...,None]
        rim=np.exp(-((e-1.04)/.15)**2)*.85*(1-min(1,max(0,lid-.4)*1.6)); cur=q[s][...,:3]; skin=g["lid"][s]; big=(1-sm(1.0,1.3,e))[...,None]; cur=cur*(1-big)+skin*big; cur=cur*(1-op[...,None])+c*op[...,None]; cur=cur*(1-rim[...,None])+np.array((44,38,34),np.float32)*rim[...,None]
        if lid>.01:
            ed=-ry-1.5+(2*ry-1.5)*lid-1.6*(Xe/rx)**2*(1-lid)-(4.5*lid**3)*(Xe/rx)**2; cv=((1-sm(-.8,.8,Ye-ed))*(1-sm(.95,1.5,e)))[...,None]; cur=cur*(1-cv)+skin*cv
            be=(sm(-.8,.8,Ye-ed)*sm(.8,1.,lid)*(1-sm(.95,1.5,e)))[...,None]; cur=cur*(1-be)+skin*be; ln=(np.exp(-((Ye-ed)/(1.0+.5*lid**3))**2)*(1-sm(.9,1.1,np.abs(Xe)/rx))*min(1,lid*3))[...,None]*.85; cur=cur*(1-ln)+np.array((46,38,33),np.float32)*ln
        q[s][...,:3]=cur
    return q
# ---- the sofa
PULL=[(2.35,16),(3.55,26)]
def width(t):
    w=key(t,[(0,500),(1.45,500),(2.3,745),(2.62,732),(3.5,1000),(9.75,1000),(11.15,500),(12,500)])
    if 1.3<t<1.5: pass
    for a,k in PULL:
        if t>a: w+=k*math.exp(-(t-a)/.16)*math.sin(20*(t-a))*(-1)
    if t>11.15: w-=16*math.exp(-(t-11.15)/.14)*math.sin(20*(t-11.15))*float(1-sm(11.7,12,t))
    return w
ends=lambda t:(540-width(t)/2,540+width(t)/2)
SC=[5.05,5.50,5.95,6.40,6.85]; SD=.34; OFFC,GAP=145.,150.
def dogx(t):
    L,R=ends(t); far=R-205; dock=L+OFFC+GAP
    if t<5.0: return far,0,0
    if t>=SC[-1]+SD: return dock,0,0
    n=0; f=0.
    for i,a in enumerate(SC):
        if t>=a+SD: n=i+1
        elif t>=a: f=(t-a)/SD
    return far+(dock-far)*(n+float(sm(0,1,f)))/5,(f if 0<f<1 else 0),(n%2)*2-1
def ring(t,a,A,tau,w):
    return A*math.exp(-(t-a)/tau)*math.cos(w*(t-a)) if t>=a else 0.
def dip(x,t):
    L,_=ends(t); xc=L+OFFC; xd,f,_=dogx(t); air=math.sin(math.pi*f) if f else 0
    b=sum(ring(t,a+SD,7,.10,24) for a in SC if t<a+1.6); return 4.5*np.exp(-((x-xc)/62)**2)+(9*(1-air)+b)*np.exp(-((x-xd)/80)**2)
def sofa(F,t):
    L,R=ends(t); y0,y1=880,1170; x0,x1=max(0,int(L-14)),min(W,int(R+14)); Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32)
    F[1125:1200]*=1-(np.exp(-(np.abs((xx0[1125:1200]-540)/((R-L)/2+8))**6+((yy0[1125:1200]-GND)/8)**2))*.33)[...,None]*np.array((.62,.68,.78),np.float32)
    v=(Y-GND)/KS+961; dd=dip(X[0],t)[None]/KS; w=sm(796,812,v)*(1-sm(840,905,v)); v2=v-dd*w
    def side(u): return cv2.remap(SO,(u-25).astype(np.float32),(v2-675).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    a=side(38+(X-L)/KS); b=side(1496-(R-X)/KS); m=sm(500,580,X)[...,None]; q=a*(1-m)+b*m
    # folds that gather when it is short
    g=float(sm(1000,520,R-L)); q[...,:3]*=(1-.015*g*np.exp(-((X-540)/70)**2)*(1+np.sin(X/7.5)))[...,None]
    over(F,q,x0,y0)
def pose(who,t):
    p=TAU*t/DUR; L,R=ends(t); vel=(width(min(t+.03,DUR))-width(max(t-.03,0)))/.06
    lean=pulse(t,7.15,7.7,11.2,11.9)+float(1-sm(1.45,1.8,t))+float(sm(11.2,11.9,t)); lean=min(1,lean)
    if who is CAT:
        x=L+OFFC; hit=ring(t,7.35,1,.16,16) if t>7.35 else 0; up=pulse(t,3.7,4.3,4.9,5.3); dread=pulse(t,5.3,5.8,7.1,7.4)
        return dict(x=x,y=SEAT+float(dip(np.array([x]),t)[0]),lean=-5.5*lean-2.2*hit+vel*.006-1.5*dread,tall=1+.006*math.sin(3*p)+.022*up-.018*lean+.012*hit,chest=.012*math.sin(3*p)+.012*up,
            tilt=-3*lean+1.5*up+key(t,[(0,0),(8.2,0),(8.6,3),(9.5,3),(9.9,0),(12,0)]),dy=-4*up+3*lean,ear=float(.75*lean+.5*dread)*(1-.4*up),
            gx=key(t,[(0,0),(.35,0),(.55,3.6),(1.0,3.6),(1.2,0),(5.35,0),(5.6,3.8),(7.0,3.8),(7.2,0),(7.95,0),(8.2,3.8),(8.75,3.8),(9.0,0),(12,0)]),gy=0,
            lid=max(.22+.12*lean,.98*pulse(t,3.75,4.15,5.0,5.18),pulse(t,1.22,1.29,1.32,1.4),.60*pulse(t,7.3,7.5,11.8,12.2),.60*float(1-sm(-.2,.3,t)),pulse(t,9.05,9.35,9.5,9.8),pulse(t,10.6,10.67,10.7,10.8))*(1-.6*pulse(t,5.18,5.35,5.8,6.3)))
    x,f,sd=dogx(t); air=math.sin(math.pi*f) if f else 0; land=sum(ring(t,a+SD,1,.09,24) for a in SC if t<a+1); surprise=pulse(t,1.5,1.7,3.4,3.9); look=pulse(t,4.0,4.3,7.0,7.3)
    pant=math.sin(TAU*3.0*t)*(1-.7*surprise)
    return dict(x=x,y=SEAT+float(dip(np.array([x]),t)[0])-17*air,lean=-7.0*lean+vel*.006+(4.5*sd*air)-2*look*(1-air),tall=1+.008*pant-.030*land+.03*air+.014*surprise,chest=.012*pant+.02*land,
        tilt=-9*lean+key(t,[(0,0),(4.05,0),(4.35,-9),(4.9,-8),(5.1,0),(12,0)])+3*sd*air,dy=2.5*pant*.5+5*land-5*air,ear=air*.8-land*.5,
        gx=key(t,[(0,-1.5),(1.4,-1.5),(1.7,0),(3.8,0),(4.0,-3.2),(7.1,-3.2),(7.6,-1.5),(12,-1.5)]),gy=0,pant=pant,
        lid=max(.04,pulse(t,.75,.82,.84,.92),pulse(t,3.65,3.72,3.75,3.84),.97*pulse(t,7.75,8.2,9.3,9.6),pulse(t,10.9,10.97,11.,11.1)))
def draw(F,g,t):
    P=pose(g,t); k=g["k"]; x0,x1,y0,y1=max(0,int(P["x"]-190)),min(W,int(P["x"]+190)),560,1080
    # soft shadow on the seat
    sy=SEAT+float(dip(np.array([P["x"]]),t)[0]); r=62 if g["cat"] else 88; S=np.exp(-(np.abs((xx0[1000:1080,x0:x1]-P["x"])/r)**4+((yy0[1000:1080,x0:x1]-sy+2)/8)**2))*.36; F[1000:1080,x0:x1]*=1-S[...,None]*np.array((.9,.8,.75),np.float32)
    Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32); u=(X-P["x"])/k; h=(P["y"]-Y)/k
    a=np.radians(P["lean"])*np.clip(h/330,0,1.25); u=u*np.cos(a)-0*h; u=u-np.where(h>0,h,0)*np.tan(a)*.62; h=np.where(h>0,h/P["tall"],h)
    v=g["fy"]-h; u=u/(1+P["chest"]*np.exp(-((h-200)/110)**2))+g["cx"]
    nx,ny=g["neck"]; w=sm(g["hw"][0],g["hw"][1],v); b=np.radians(P["tilt"])*w; x,y=u-nx,v-ny-P["dy"]/k*w; c,z=np.cos(b),np.sin(b); u,v=c*x+z*y+nx,-z*x+c*y+ny
    if g["cat"]:   # ears go sideways when displeased
        e=sm(226,190,v)*sm(12,30,np.abs(u-g["cx"])); u=u-np.sign(u-g["cx"])*P["ear"]*11*e; v=v-P["ear"]*13*e
    else:          # ears flap, tongue bounces
        e=sm(58,90,np.abs(u-1027))*sm(222,170,v)*sm(70,130,v); u=u-np.sign(u-1027)*P["ear"]*13*e; v=v+P["ear"]*16*e; q=np.exp(-((u-1029)/24)**4)*sm(186,236,v)*(1-sm(243,262,v)); v=v-P["pant"]*3.2*q
    q=cv2.remap(eyes(g,P["gx"],P["gy"],min(1,P["lid"])),(u-g["x0"]).astype(np.float32),(v-g["y0"]).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); over(F,q,x0,y0)
def frame(t):
    t=t%DUR; F=B.copy(); sofa(F,t); draw(F,CAT,t); draw(F,DOG,t); return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[.7,4.5,8.5]); Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[600:1180],(720,387),interpolation=cv2.INTER_AREA) for x in z]) for z in ((0,1.0,2.0),(3.0,3.55,4.6),(5.2,5.7,6.1),(6.6,7.4,8.4),(9.2,10.4,11.3))])).save("z.png")
        c=lambda t,x,y,w:cv2.resize(frame(t)[y:y+int(w*.75),x:x+w],(700,525),interpolation=cv2.INTER_CUBIC); Image.fromarray(np.hstack([c(.8,350,640,330),c(4.6,90,700,200),c(8.5,80,640,330)])).save("e.png")
    else: run(frame,"sofa.wav","bigger-sofa.mp4")

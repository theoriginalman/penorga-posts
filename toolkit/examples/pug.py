import sys; sys.path.insert(0,"../toolkit")
from base import *
raw=np.asarray(Image.open("pug_raw.png").convert("RGB"),np.float32)
BX=(175,570,30,565); CX2=(940,1355,30,565)
PG=[dict(sp=cutout(raw,BX,20),x0=175,y0=30,cx=372,neck=(377,258),eyes=[(317,152.6,13.2),(437.8,150.6,13.2)],fur=0),
    dict(sp=cutout(raw,CX2,20),x0=940,y0=30,cx=1147,neck=(1149,262),eyes=[(1089.4,155,13.8),(1212,153.2,14)],fur=1)]
BEN=cutout(raw,(505,1025,690,925),20)
def bead(c,r,keep):
    x,y=c; R_=r+5; p=raw[y-R_:y+R_,x-R_:x+R_]; yy,xx=np.mgrid[-R_:R_,-R_:R_]; rr=np.hypot(xx,yy); an=np.arctan2(yy,xx)
    m=(1-sm(r-1.2,r+1.2,rr+1.6*np.cos(an*11)))*keep(p); m=cv2.GaussianBlur(cv2.morphologyEx(m.astype(np.float32),cv2.MORPH_CLOSE,np.ones((5,5))),(0,0),.7); return np.dstack([p,m*255]).astype(np.float32)
ye=lambda p:p[...,1]>150; og=lambda p:p[...,1]<158; yl=lambda p:p[...,2]<112; cr=lambda p:p[...,2]>104
FLW=[[bead((129,614),35,og),bead((133,660),33,ye)],[bead((1153,634),36,yl),bead((1160,692),34,cr)]]
B=quote_poster(["The people asking when you\u2019ll","get married never look like","they\u2019re recommending it."],None,y=238)
KP,KB,SEAT,CXS=.80,1.26,1058.,(401.,681.)
yy0,xx0=np.mgrid[0:H,0:W].astype(np.float32); bx0=541; GND=SEAT+(906-728)*KB
B*=1-(np.exp(-(np.abs((xx0-bx0)/330)**4+((yy0-GND+2)/9)**2))*.33)[...,None]*np.array((.62,.68,.78),np.float32)
Y,X=np.mgrid[1010:1300,200:880].astype(np.float32); over(B,cv2.remap(BEN,((X-bx0)/KB+763-505).astype(np.float32),((Y-SEAT)/KB+728-690).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)),200,1010)
for g in PG:
    a=g['sp'][...,3]; er=cv2.GaussianBlur(cv2.erode(a,np.ones((5,5),np.uint8)),(0,0),.8); w=sm(440,480,np.arange(a.shape[0],dtype=np.float32))[:,None]; g['sp'][...,3]=a*(1-w)+er*w
for cx_ in CXS: B*=1-(np.exp(-(np.abs((xx0-cx_)/128)**4+((yy0-SEAT+4)/11)**2))*.34)[...,None]*np.array((.7,.85,1.),np.float32)
# lids: the painted skin around the eye, grown over it
for g in PG:
    b=np.clip(g["sp"][...,:3],0,255).astype(np.uint8); m=np.zeros(b.shape[:2],np.uint8)
    for x,y,r in g["eyes"]: cv2.ellipse(m,(int(x-g["x0"]),int(y-g["y0"])),(21,18),0,0,360,255,-1)
    L=cv2.inpaint(b,m,7,cv2.INPAINT_TELEA).astype(np.float32); n=np.random.default_rng(3).normal(0,1,L.shape[:2]).astype(np.float32); n=cv2.GaussianBlur(n,(0,0),1.0); base=np.array((112,90,73) if g["fur"]==0 else (162,148,135),np.float32); Lf=np.zeros_like(L)+base; Yg,Xg=np.mgrid[0:L.shape[0],0:L.shape[1]].astype(np.float32); st=np.random.default_rng(6).normal(0,1,L.shape[:2]).astype(np.float32); st=cv2.GaussianBlur(st,(0,0),sigmaX=.9,sigmaY=.9); st/=st.std(); lit=np.zeros(L.shape[:2],np.float32); mm=lit.copy()
    for x,y,r in g["eyes"]:
        dx,dy=(Xg-(x-g["x0"])),(Yg-(y-g["y0"])); e=(dx/20)**2+(dy/17)**2; lit+=np.exp(-((dx/13)**2+((dy+1)/9)**2))*.26-.26*np.exp(-((dy+9.5-.018*dx**2)/1.5)**2)*sm(18,13,np.abs(dx))-.13*sm(.5,1.2,e); mm=np.maximum(mm,1-sm(.55,1.45,e))
    Lf=Lf*(.86+lit)[...,None]+st[...,None]*5; g["lid"]=np.clip(L*(1-mm[...,None])+Lf*mm[...,None],0,255)
    g["yy"],g["xx"]=np.mgrid[0:b.shape[0],0:b.shape[1]].astype(np.float32)
def pulseq(t,*k): return pulse(t%DUR,*k)
def key(t,ks):
    t=t%DUR
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
def eyes(g,gx,gy,wide,lid):
    q=g["sp"].copy()
    for x,y,r in g["eyes"]:
        x-=g["x0"]; y-=g["y0"]; yy,xx=g["yy"],g["xx"]; s=(slice(int(y-26),int(y+26)),slice(int(x-30),int(x+30))); Xe,Ye=xx[s]-x,yy[s]-y
        rx,ryu,ryl=18.2,14.2+2.2*wide,14.6+.8*wide; e=(np.abs(Xe)/rx)**2.3+(np.abs(Ye)/np.where(Ye<0,ryu,ryl))**2.0; op=1-sm(.90,1.06,e)
        c=np.zeros(Xe.shape+(3,),np.float32)+np.array((226,212,198),np.float32); c*=(1-.38*sm(2,-14,Ye)-.22*sm(.45,1,e))[...,None]
        d=np.hypot(Xe-gx,Ye-gy); ir=1-sm(r-.9,r+.7,d); br=np.array((116,68,38),np.float32)*(.62+.55*sm(-6,11,Ye-gy))[...,None]; ring=sm(r-3.2,r-.6,d)[...,None]; br=br*(1-.72*ring)
        pu=(1-sm(7.0,8.6,np.hypot(Xe-gx,Ye-gy+.6)))[...,None]; br=br*(1-pu)+np.array((26,25,29),np.float32)*pu; c=c*(1-ir[...,None])+br*ir[...,None]
        for hx,hy,ax,ay,al in ((3.6,-6.2,3.7,2.5,.93),(-4.2,-4.6,2.4,1.7,.45)):
            h=(1-sm(.75,1.15,np.hypot((Xe-hx-.55*gx)/ax,(Ye-hy-.4*gy)/ay)))[...,None]*al; c=c*(1-h)+np.array((248,248,246),np.float32)*h
        c*=(1-.55*sm(-ryu+5,-ryu-1,Ye))[...,None]
        rim=(np.exp(-((e-1.03)/.13)**2)*.75)[...,None]; cur=q[s][...,:3]; skin=g["lid"][s]
        big=(1-sm(1.0,1.25,e))[...,None]; cur=cur*(1-big)+skin*big; o=op[...,None]; cur=cur*(1-o)+c*o; rim=rim*(1-min(1,max(0,lid-.35)*1.7)); cur=cur*(1-rim)+np.array((38,33,32),np.float32)*rim
        if lid>.01:
            edge=-ryu-2+(ryu+ryl-3.5)*lid-2.6*(Xe/rx)**2*(1-.4*lid)*(1-lid)-5.5*lid**3*(Xe/rx)**2; cv=((1-sm(-1,1,Ye-edge))*(1-sm(.95,1.5,e)))[...,None]; below=(sm(-1,1,Ye-edge)*sm(.80,1.0,lid)*(1-sm(.95,1.5,e)))[...,None]; cur=cur*(1-below)+skin*1.04*below; sk=skin*(1-.12*np.exp(-((Ye-edge+7)/3)**2))[...,None]; cur=cur*(1-cv)+sk*cv
            ln=(np.exp(-((Ye-edge)/(1.25+.5*lid**3))**2)*(1-sm(.9,1.1,np.abs(Xe)/rx))*min(1,lid*3))[...,None]*.85; cur=cur*(1-ln)+np.array((30,26,26),np.float32)*ln
        q[s][...,:3]=cur
    return q
def pose(i,t):
    p=TAU*t/DUR; br=math.sin(3*p+i*1.3)
    if i==0:
        ask=key(t,[(0,0),(.95,0),(1.9,1),(4.9,1),(5.9,-.35),(7.2,-.2),(10.6,0),(12,0)])
        return dict(sc=1+.055*max(0,ask),tilt=key(t,[(0,0),(1.2,0),(2.1,7.5),(3.0,7.0),(3.4,-5.5),(4.7,-5),(5.8,1.5),(7.2,0),(12,0)]),dy=-7*max(0,ask)+10*max(0,-ask)*1.6,dx=0,chest=.012*br+.012*max(0,ask),tall=1+.006*br+.012*ask,
            brow=max(0,ask)*7,ear=ask*6,jowl=0,wide=max(0,ask),gx=key(t,[(0,0),(7.25,0),(7.6,9),(9.35,9),(9.7,0),(12,0)]),gy=-1.5*max(0,ask),
            lid=max(.10,pulse(t,.45,.53,.56,.66),pulse(t,2.55,2.62,2.64,2.72),pulse(t,6.15,6.23,6.27,6.38),pulse(t,10.2,10.32,10.42,10.6),.10)*(1-.9*max(0,ask) if not 2.5<t<2.8 else 1))
    inh=key(t,[(0,0),(3.75,0),(4.85,1),(5.0,1),(6.9,-1),(8.2,-.75),(11,0),(12,0)]); blow=pulse(t,4.98,5.2,6.3,7.0)
    return dict(sc=1,tilt=key(t,[(0,0),(4.0,0),(4.9,-1.5),(6.8,3.0),(8.6,2),(11,0),(12,0)]),dy=-9*max(0,inh)+20*max(0,-inh),dx=0,chest=.010*br*(1-abs(inh))+.065*max(0,inh)+.035*max(0,-inh),tall=1+.006*br+.035*max(0,inh)-.040*max(0,-inh),
        brow=3*max(0,inh)-3*max(0,-inh),ear=-5*max(0,-inh)+2*max(0,inh),jowl=blow,wide=0,gx=key(t,[(0,0),(2.95,0),(3.3,-9),(3.95,-9),(4.3,0),(7.95,0),(8.35,-9),(9.4,-9),(9.75,0),(12,0)]),gy=0,
        lid=max(.16,pulse(t,1.35,1.43,1.46,1.56),.62*pulse(t,4.3,4.9,6.9,7.6),pulse(t,5.3,5.7,6.4,7.0)*.76,pulse(t,10.2,10.32,10.42,10.6)))
def maps(i,t,P,Xs,Ys):
    """screen -> sprite coordinates"""
    g=PG[i]; u=(Xs-CXS[i])/KP+g["cx"]; v=(Ys-SEAT)/KP+546; h=546-v
    v=546-h/(1+(P["tall"]-1)*sm(0,120,h)); h=546-v; u=(u-g["cx"])/(1+P["chest"]*np.exp(-((h-190)/115)**2))+g["cx"]
    nx,ny=g["neck"]; w=sm(330,235,v); a=np.radians(P["tilt"])*w; x,y=u-nx,v-ny-P["dy"]/KP*w; s=1+(P["sc"]-1)*w; c,z=np.cos(a),np.sin(a); x,y=(c*x+z*y)/s,(-z*x+c*y)/s; u,v=x+nx,y+ny
    ex=(g["eyes"][0][0]+g["eyes"][1][0])/2
    b=np.exp(-(((np.abs(u-ex)-52)/30)**2+((v-122)/16)**2)); v=v+P["brow"]*b
    e=sm(92,112,np.abs(u-ex))*sm(178,150,v); v=v+P["ear"]*e*1.2; u=u-np.sign(u-ex)*P["ear"]*e*.6
    if P["jowl"]>0:
        j=np.exp(-(((np.abs(u-ex)-34)/30)**2+((v-226)/24)**2)); u=u-np.sign(u-ex)*P["jowl"]*j*(4+3.2*math.sin(TAU*9*t)); v=v-P["jowl"]*j*3.0*math.sin(TAU*9*t+1)
    return u,v
def fwd(i,P,u,v,t):   # sprite point -> screen, by a few corrections
    g=PG[i]; X_,Y_=(u-g["cx"])*KP+CXS[i],SEAT+(v-546)*KP; x,y=np.array([X_],np.float32),np.array([Y_],np.float32); Q=dict(P); Q["jowl"]=0
    for _ in range(8): a,b=maps(i,t,Q,x,y); x=x+(u-a)*KP*.9; y=y+(v-b)*KP*.9
    return float(x[0]),float(y[0])
# garlands: beads on a hanging chain, stepped twice so it repeats
NB,SG=15,25.5; ends=[[(-98,238),(98,238)],[(-103,242),(103,242)]]; ST=[]
for i in (0,1):
    nx=PG[i]["neck"][0]; A=np.zeros((int(DUR*FPS)+1,2,2))
    for f in range(len(A)): P=pose(i,(f/FPS)%DUR); A[f]=[fwd(i,P,nx+e[0],e[1],0) for e in ends[i]]
    at=lambda t:(lambda f:A[int(f)]*(1-f%1)+A[min(int(f)+1,len(A)-1)]*(f%1))((t%DUR)*FPS)
    e=at(0); s=np.linspace(0,1,NB)[:,None]; p=e[0]*(1-s)+e[1]*s; p[:,1]+=np.sin(np.pi*s[:,0])*120; q=p.copy(); out=np.zeros((360,NB,2)); dt=1/240
    for n in range(int(2*DUR/dt)):
        t=n*dt; T=t%DUR; v=(p-q)*.975; q=p.copy(); p=p+v; gr=np.full(NB,900.); fx=np.zeros(NB)
        if i==1:
            bl=pulse(T,5.0,5.2,6.2,6.9); mid=np.sin(np.pi*np.arange(NB)/(NB-1)); gr=gr-bl*mid*2050*(.66+.34*math.sin(TAU*2.6*T)); fx=bl*mid*420*np.sin(TAU*4.3*T+np.arange(NB)*.8)
        p[:,1]+=gr*dt*dt; p[:,0]+=fx*dt*dt; e=at(t); p[0],p[-1]=e
        for _ in range(25):
            d=p[1:]-p[:-1]; l=np.maximum(np.hypot(d[:,0],d[:,1]),1e-3)[:,None]; c=d*(1-SG/l)*.5; p[1:]-=c; p[:-1]+=c; p[0],p[-1]=e
        if n%8==0 and t>=DUR-1e-6: out[int(round((t-DUR)*FPS))%360]=p
    ST.append(out); print("garland",i,"repeats within",np.abs(out[0]-p).max().round(2))
def pug(F,i,t):
    P=pose(i,t); g=PG[i]; x0,x1,y0,y1=int(CXS[i]-205),int(CXS[i]+205),590,1075; Ys,Xs=np.mgrid[y0:y1,x0:x1].astype(np.float32); u,v=maps(i,t,P,Xs,Ys)
    q=cv2.remap(eyes(g,P["gx"],P["gy"],P["wide"],min(1,P["lid"])),(u-g["x0"]).astype(np.float32),(v-g["y0"]).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); over(F,q,x0,y0)
    pt=ST[i][int(round(t*FPS))%360]; shd=np.zeros((y1-y0,x1-x0),np.float32)
    for x,y in pt: cv2.circle(shd,(int(x-x0),int(y-y0+7)),19,1.,-1)
    s=cv2.GaussianBlur(shd,(0,0),7)[...,None]*.30*q[...,3:]/255; F[y0:y1,x0:x1]*=1-s*np.array((.8,.9,1.),np.float32)
    order=sorted(range(NB),key=lambda j:-abs(j-(NB-1)/2))
    for j in order:
        sp=FLW[i][j%2]; a=pt[max(0,j-1)]; b=pt[min(NB-1,j+1)]; an=math.atan2(b[1]-a[1],b[0]-a[0])+j*1.9; R_=26; x,y=pt[j]; X0,Y0_=int(x)-R_,int(y)-R_; YY,XX=np.mgrid[Y0_:Y0_+2*R_,X0:X0+2*R_].astype(np.float32); dx,dy=(XX-x)/.50,(YY-y)/.50; c,z=math.cos(an),math.sin(an); h=sp.shape[0]/2
        over(F,cv2.remap(sp,(c*dx+z*dy+h).astype(np.float32),(-z*dx+c*dy+h).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)),X0,Y0_)
    ex=g["neck"][0]; hm=1-sm(.93,1.03,(np.abs(u-ex)/137)**2.6+(np.abs(v-160)/np.where(v>160,107,130))**2.6); q[...,3]*=hm; over(F,q,x0,y0)
def frame(t):
    t=t%DUR; F=B.copy(); pug(F,1,t); pug(F,0,t); return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[0,2.4,3.6,4.9,5.7,8.8]); Image.fromarray(np.vstack([np.hstack([frame(x)[600:1080,210:880] for x in z]) for z in ((0,2.5),(5.55,6.1),(8.8,10.38))])).save("z.png")
    elif sys.argv[1]=='e':
        c=lambda t,x:cv2.resize(frame(t)[655:790,x:x+240],None,fx=3.2,fy=3.2,interpolation=cv2.INTER_CUBIC); Image.fromarray(np.vstack([np.hstack([c(5.0,560),c(6.0,560)]),np.hstack([c(10.35,280),c(10.38,560)])])).save('e.png'); Image.fromarray(np.hstack([frame(t)[600:1080,540:880] for t in (5.0,5.25,5.6,6.0,6.6)])).save('s.png')
    else: run(frame,"pug.wav","recommending-pugs.mp4")

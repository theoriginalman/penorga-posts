import sys; sys.path.insert(0,"../toolkit")
from base import *
from scipy.optimize import least_squares
raw=np.asarray(Image.open("mice_raw.png").convert("RGB"),np.float32); ck=np.asarray(Image.open("cake_raw.png").convert("RGB"),np.float32); PAP=np.median(raw[:60].reshape(-1,3),axis=0)
def soft(spr,n,lo,hi):
    """take the paper colour out of a sprite's rim so it can overlap other paint without a halo"""
    m=(spr[...,3]>128).astype(np.uint8); inn=cv2.GaussianBlur(cv2.erode(m,np.ones((n,n),np.uint8)).astype(np.float32),(0,0),1.2)
    d=np.abs(spr[...,:3]-PAP).max(2); a=np.maximum(np.clip((d-lo)/(hi-lo),0,1),inn); c=np.clip(PAP+(spr[...,:3]-PAP)/np.maximum(a,.35)[...,None],0,255)
    return np.dstack([c,np.minimum(spr[...,3],a*255)]).astype(np.float32)
rm=lambda q,u,v:cv2.remap(q,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
pre=lambda q:np.dstack([q[...,:3]*(q[...,3:]/255),q[...,3:]])            # premultiplied sprites
def put(F,q,x0,y0):
    h,w=q.shape[:2]; F[y0:y0+h,x0:x0+w]=F[y0:y0+h,x0:x0+w]*(1-q[...,3:]/255)+q[...,:F.shape[2]]
def key(t,ks):
    t=t%DUR
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
def ring(t,a,A,tau,w): t=(t-a)%DUR; return A*math.exp(-t/tau)*math.sin(w*t)
yy,xx=np.mgrid[0:490,0:540].astype(np.float32)
# ------- cut each mouse (both built facing right) into tail, body, far arm, near arm
def parts(im,o,eye):
    s=cutout(im,(10,550,230,720),12); d=np.abs(s[...,:3]-PAP).max(2); s[...,3]*=1-(yy>440)*(d<52)*(s[...,0]-s[...,1]<26)*(xx<460)*sm(438,446,yy)   # painted ground shadow away
    s=soft(s,7,6,46); ox,oy=o
    tl=1-sm(-3,3,xx-(212+ox+(yy-440)*.15)); tl=tl*(yy>345); T=s.copy(); T[...,3]*=tl; b=s.copy(); b[...,3]*=1-(tl*(xx<206+ox))
    poly=np.array([(330,205),(372,196),(399,200),(414,208),(428,215),(436,212),(470,220),(488,214),(500,190),(530,185),(530,215),(505,256),(478,264),(434,276),(405,283),(372,280),(335,262)],np.float32)+(ox,oy)
    m=np.zeros(s.shape[:2],np.uint8); cv2.fillPoly(m,[poly.astype(np.int32)],255); m=cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),1.6)
    arm=s.copy(); arm[...,3]*=m*sm(350+ox,388+ox,xx+.35*(yy-240-oy))
    # chest behind the arm: borrowed from the belly just below
    cl=np.roll(s,-70,axis=0); w=cv2.GaussianBlur((m>.15).astype(np.float32),(0,0),2.4)*sm(352+ox,372+ox,xx); w=np.where(xx>433+ox,np.maximum(w,m>.02),w)[...,None]
    b=pre(b)*(1-w)+pre(cl)*w
    far=((yy<222+oy+(xx-432-ox)*.11)&(xx>428+ox)&(xx<488+ox)).astype(np.float32); fx=arm.copy(); fx[...,3]*=cv2.dilate(far,np.ones((5,5))); nr=arm.copy(); nr[...,3]*=1-far
    # eyelid paint
    q=np.clip(s[...,:3],0,255).astype(np.uint8); e=np.zeros(q.shape[:2],np.uint8); cv2.circle(e,eye,23,255,-1); L=cv2.inpaint(q,e,5,cv2.INPAINT_TELEA).astype(np.float32); g=s[150+oy:198+oy,296:344,:3]; g=g-cv2.GaussianBlur(g,(0,0),4)
    L[eye[1]-24:eye[1]+24,eye[0]-24:eye[0]+24]+=g*.8*(e[eye[1]-24:eye[1]+24,eye[0]-24:eye[0]+24,None]/255)+2
    return dict(T=pre(T),B=b,F=pre(fx),N=pre(nr),L=L,eye=eye,o=o)
MA=parts(raw,(0,0),(441,124)); MB=parts(raw[:,::-1].copy(),(0,3),(437,129)); MS=[MA,MB]
B0=quote_poster(["Love is two liars and","one last slice of cake."],None,y=365)
K=.78; GND=1168.; AX=258.; SX=320.; SY=468.; Y0,Y1,WX=780,1200,660          # mouse frame: axis at x=AX, facing right
KC=.434*K; NEAR=175*K; CXA=AX+NEAR+(513-207)*KC; CXB=W-(AX+NEAR+(820-513)*KC); D=CXB-CXA
# ------- the cake: nudged across, then glides to a stop
def ez(u): u=min(max(u,0),1); u=1-(1-u)**1.45; return u*u*u*(10-15*u+6*u*u)
P1,P2,DP=2.55,8.05,1.35
def cake(t): return ez((t-P1)/DP) if t<P2 else 1-ez((t-P2)/DP)
_c=soft(cutout(ck,(190,840,70,940),14),7,6,40); _c=pre(_c); CK=cv2.resize(_c,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); CKB=(513-190)/2,(920-70)/2
def draw_cake(F,t):
    x=CXA+D*cake(t); w=math.radians(ring(t,P1+.98,1.5,.28,15)-ring(t,P2+.98,1.5,.28,15)); acc=0
    x0,y0=int(x)-130,820; Y,X=np.mgrid[y0:1200,x0:x0+260].astype(np.float32); dx,dy=X-x,Y-GND-1; c,s=math.cos(w),math.sin(w); u,v=(c*dx+s*dy)/(KC*2),(-s*dx+c*dy)/(KC*2)
    put(F,rm(CK,u+CKB[0]-.25,v+CKB[1]-.25),x0,y0)
# ------- poses.  lean, head pitch (+ = down), arm drop, wrist, lid, ears back, sniff
LA0,LB0=6.8,6.6
A=dict(lean=[(0,LA0-4),(1.35,LA0),(1.95,-6),(2.5,-1),(3.2,3),(4.1,-4),(8.6,-4),(9.15,-7),(9.9,-2),(12,LA0-4)],
  head=[(0,1),(1.35,3),(1.9,-11),(2.5,-7),(3.3,-10),(4.2,-14),(5.3,-14),(5.8,-7),(6.75,-6),(7.15,-14),(8.5,-14),(9.1,-3),(10.0,1),(12,1)],
  arm=[(0,44),(1.4,42),(1.85,2),(2.5,4),(4.1,10),(8.6,10),(9.2,2),(10.4,38),(12,44)],
  lid=[(0,.10),(.55,.10),(.62,1),(.68,1),(.8,.10),(1.42,.10),(1.6,1),(5.35,1),(5.7,.42),(6.72,.36),(6.85,1),(8.55,1),(8.8,0),(10.1,.10),(10.2,1),(10.27,1),(10.42,.1),(12,.10)],
  ear=[(0,-3),(1.4,-4),(1.7,9),(4,5),(5.4,5),(5.8,-3),(6.7,-3),(6.95,8),(8.5,5),(9,-5),(12,-3)],
  sn=[(0,1),(1.3,1),(1.5,0),(10,0),(10.7,1),(12,1)])
Bk=dict(lean=[(0,-4),(3.1,-4),(3.75,-7),(4.5,-2),(6.45,LB0),(7.0,-6),(8.0,-1),(8.7,3),(9.6,-4),(12,-4)],
  head=[(0,-14),(.55,-14),(1.0,-7),(1.5,-6),(1.85,-14),(3.0,-14),(3.6,-2),(4.6,1),(6.45,2),(6.95,-12),(8.0,-7),(8.8,-10),(9.7,-14),(12,-14)],
  arm=[(0,10),(3.1,10),(3.7,2),(4.9,40),(6.5,42),(6.9,2),(8.0,4),(9.6,10),(12,10)],
  lid=[(0,1),(.5,1),(.85,.42),(1.45,.36),(1.6,1),(3.05,1),(3.35,0),(4.7,.1),(4.8,1),(4.87,1),(5.0,.1),(6.0,.22),(6.5,.05),(6.62,0),(6.85,1),(12,1)],
  ear=[(0,5),(.6,5),(1.0,-3),(1.5,-3),(1.75,8),(3,5),(3.5,-5),(6.4,-4),(6.75,9),(9,5),(12,5)],
  sn=[(0,0),(4.6,0),(5.3,1),(6.4,1),(6.6,0),(12,0)])
KY=[A,Bk]; PT=[P1,P2]; U=np.linspace(0,1,151); LS=450*K; SH=(372.,236.); HL=(507.,236.); LA=150*K
def spine(P0,th,L):
    ds=L/(len(th)-1); m=(th[1:]+th[:-1])/2; return P0[0]+np.r_[0,np.cumsum(np.sin(m))*ds],P0[1]+np.r_[0,np.cumsum(np.cos(m))*ds]
def bspine(t,i,lean,head):
    st=1+.008*math.sin(TAU*3*t/DUR+i)+.0012*max(0,lean); S=U*450; th=np.radians(180-lean*1.12*sm(25,215,S)-head*sm(222,300,S)); return (*spine((AX,GND),th,LS*st),th,LS*st)
def bpt(sp,p):
    x,y,th,L=sp; s=(SY-p[1])*L/450; n=-(p[0]-SX)*K; j=int(round(min(max(s/L,0),1)*150)); e=s-j*L/150; a=th[j]; return x[j]+e*math.sin(a)+n*math.cos(a),y[j]+e*math.cos(a)-n*math.sin(a),a
def aspine(sp,arm,wr):
    x,y,a=bpt(sp,SH); S=U*150; r=(math.pi-a); th=math.pi/2-r-np.radians(arm*(.55+.45*sm(20,70,S)))-np.radians(wr)*sm(92,122,S); return (*spine((x,y),th,LA),th,LA)
def apt(ar,p):
    x,y,th,L=ar; s=(p[0]-SH[0])*K; n=(SH[1]-p[1])*K; j=int(round(min(max(s/L,0),1)*150)); e=s-j*L/150; a=th[j]; return np.array([x[j]+e*math.sin(a)+n*math.cos(a),y[j]+e*math.cos(a)-n*math.sin(a)])
HY=GND-(922-528)*KC
def rimx(t,i): c=cake(t); c=c if i==0 else 1-c; return AX+NEAR+D*c
def solve(t,i,head):
    f=lambda z:(apt(aspine(bspine(t,i,z[0],head),z[1],-.55*z[1]),HL)-np.array([rimx(t,i)-2,HY]))
    o=least_squares(lambda z:np.r_[f(z),.01*z[0]],[8.,20.],bounds=([-12,-30],[40,80]),x_scale=[5,10]); return o.x
def pose(t,i):
    k=KY[i]; g=lambda n:key(t,k[n]); lean,head,arm=g("lean"),g("head"),g("arm"); t0=PT[i]; wr=-.1*arm+16*float(sm(25,44,arm))
    lean+=.5*math.sin(TAU*3*t/DUR+i); no=pulse(t,t0-.95,t0-.75,t0-.45,t0-.3); arm+=9*no*math.sin(TAU*2.6*(t-t0+.95)); head+=3.8*no*math.sin(TAU*2.6*(t-t0+.95)+.8)
    c=float(sm(t0-.42,t0-.02,t)*(1-sm(t0+.45,t0+1.5,t)))
    if c>0:
        tt=min(max(t,t0),t0+.95); z=solve(t0+.34+.19*math.tanh((tt-t0-.34)/.19) if tt>t0+.34 else tt,i,head); lean=lean*(1-c)+z[0]*c; arm=arm*(1-c)+z[1]*c; wr=wr*(1-c)-.55*z[1]*c
    return lean,head,arm,wr,g("lid"),g("ear"),g("sn")
def field(sp,box,q=3):
    x,y,th,L=sp; x0,x1,y0,y1=box; gx,gy=np.meshgrid(np.arange(x0,x1+q,q,dtype=np.float32),np.arange(y0,y1+q,q,dtype=np.float32)); n=len(th)
    i=((gx[...,None]-x[::3])**2+(gy[...,None]-y[::3])**2).argmin(-1)*3; 
    for _ in range(2):                                                   # refine to the true nearest point so there are no steps
        s=(gx-x[i])*np.sin(th[i])+(gy-y[i])*np.cos(th[i]); i=np.clip(i+np.round(s/(L/(n-1))).astype(int),0,n-1)
    tx,ty=np.sin(th)[i],np.cos(th)[i]; rx,ry=gx-x[i],gy-y[i]; S=i*L/(n-1)+rx*tx+ry*ty; N=rx*ty-ry*tx
    up=lambda a:cv2.warpAffine(cv2.blur(a.astype(np.float32),(3,3)),np.array([[q,0,0],[0,q,0]],np.float32),(x1-x0,y1-y0),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); return up(S),up(N)
def face(m,lid):
    s=m["B"].copy(); ex_,ey_=m["eye"]; r=26; sl=(slice(ey_-r,ey_+r),slice(ex_-r,ex_+r)); X,Y=xx[sl]-ex_,yy[sl]-ey_; R=np.hypot(X,Y); q=s[sl][...,:3]; Lp=m["L"][sl]
    sh=float(sm(.55,.95,lid)); edge=-15+24*lid+X*X*(.030*(1-sh)-.045*sh)-.10*X*(1-sh)*min(1,lid*4); cov=(1-sm(17,22.5,R))*np.maximum(1-sm(-.9,.9,Y-edge),sm(.86,1,lid))*sm(0,.05,lid)
    q=q*(1-cov[...,None])+Lp*cov[...,None]; dk=np.array((66,40,24) if m is MA else (44,50,64),np.float32)
    ln=np.exp(-((Y-edge)/(1.15+.55*lid**4))**2)*(1-sm(12,15.5,np.abs(X)))*sm(.03,.12,lid)*.88; q=q*(1-ln[...,None])+dk*ln[...,None]; pk=float(sm(.22,.34,lid)*(1-sm(.5,.65,lid))); hl=((1-sm(1.9,3.3,np.hypot(X-3.5,Y-2.0)))*pk*.9)[...,None]; s[sl][...,:3]=q*(1-hl)+250*hl; return s
WK=[[((478,152),a,l,b) for a,l,b in ((-62,66,.35),(-80,70,.25),(-99,64,.1))],[((470,158),a,l,b) for a,l,b in ((-62,66,.35),(-80,70,.25),(-99,64,.1))]]
def mouse(t,i):
    m=MS[i]; ox,oy=m["o"]; lean,head,arm,wr,lid,ear,sn=pose(t,i); p=TAU*t/DUR; O=np.zeros((Y1-Y0,WX,4),np.float32); Y,X=np.mgrid[Y0:Y1,0:WX].astype(np.float32); sp=bspine(t,i,lean,head)
    def lay(q): O[:]=O*(1-q[...,3:]/255)+q
    # tail: curls from its root, never into the ground
    u,v=(X-AX)/K+SX,(Y-GND)/K+SY+oy; rx_,ry_=225+ox,447+oy; dx,dy=(u-rx_)/.86,(v-ry_)/.86; d=np.clip(-dx/200,0,1.2); fl=7*pulse(t,1.45+5.1*i,1.7+5.1*i,2.0+5.1*i,2.9+5.1*i)
    an=np.radians((5+fl+4*math.sin(2*p+2*i))*d**1.2+5*np.sin(3*p+i*2-2.2*d)*d**2); c,s=np.cos(an),np.sin(an); lay(rm(m["T"],c*dx+s*dy+rx_,-s*dx+c*dy+ry_))
    ar=aspine(sp,arm,wr); aS,aN=field(ar,(0,WX,Y0,Y1)); au,av=aS/K+SH[0]+ox,SH[1]+oy-aN/K; au=np.where(aS<0,SH[0]+ox+aS/K,au)
    lay(rm(m["F"],au,av))
    S,N=field(sp,(0,WX,Y0,Y1)); h=S*450/sp[3]; br=1+(.012*math.sin(3*p+i*2))*np.exp(-((h-120)/80)**2); u,v=SX-N/K/br,SY-h; v=v+oy
    e=np.exp(-(((u-337)/46)**2+((v-78-oy)/48)**2)**1.5)+.8*np.exp(-(((u-385)/20)**2+((v-38-oy)/22)**2)); a=np.radians(ear+2.0*math.sin(5*p+i))*e; dx,dy=u-372,v-118-oy; c,s=np.cos(a),np.sin(a); u,v=c*dx-s*dy*-1+372,-s*dx+c*dy+118+oy
    nz=sn*np.exp(-(((u-500)/20)**2+((v-147-oy)/18)**2)); v=v+1.9*nz*math.sin(TAU*5*t); u=u-1.1*nz*math.sin(TAU*5*t+1)
    lay(rm(face(m,lid),u,v)); lay(rm(m["N"],au,av))
    # whiskers: a small fan swept back from the muzzle
    ba=bpt(sp,(478,150))[2]; rot=math.pi-ba; Lw=np.zeros(((Y1-Y0)*4,WX*4),np.uint8)
    for j,(px,py,a_,l_) in enumerate([(480,146,88,40),(474,147,112,50),(468,146,136,54),(463,142,160,50)]):
        x,y,_=bpt(sp,(px,py)); a_=math.radians(a_)+rot+.05*math.sin(4*p+j)+.09*sn*math.sin(TAU*5*t+j*.5)
        for k_ in range(16):
            f=k_/16; aa=a_-.45*f; x2,y2=x+l_*K/16*math.cos(aa),y+l_*K/16*math.sin(aa); cv2.line(Lw,(int(x*4),int((y-Y0)*4)),(int(x2*4),int((y2-Y0)*4)),int(235*(1-.8*f)),3,cv2.LINE_AA); x,y=x2,y2
    a=cv2.resize(Lw,(WX,Y1-Y0),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]*.7; lay(np.dstack([a/255*np.array((84,50,30) if i==0 else (56,64,82),np.float32),a])); return O
yb,xb=np.mgrid[0:H,0:W].astype(np.float32)
def shade(F,cx,w,g,h=8.,dy=1.):
    y0,y1=int(GND-40),int(GND+40); s=np.exp(-(np.abs((xb[y0:y1]-cx)/w)**2.6+((yb[y0:y1]-GND-dy)/h)**2))*g; F[y0:y1]*=1-s[...,None]*np.array((.62,.68,.78),np.float32)
BG=B0.copy()
for c in (AX+2*K,W-AX-2*K): shade(BG,c,118*K,.40,8.,0)
for c in (AX-190*K,W-AX+190*K): shade(BG,c,70*K,.16,5.,-4)
def frame(t):
    t=t%DUR; F=BG.copy(); shade(F,CXA+D*cake(t),182*KC,.42,7.,0); draw_cake(F,t)
    put(F,mouse(t,0),0,Y0); put(F,mouse(t,1)[:,::-1],W-WX,Y0); return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        print("cake",CXA,CXB,D); import time; z=time.time(); frame(3); print(time.time()-z)
        for tt in (2.55,2.8,3.0,3.2,3.4): print(tt,[round(v,1) for v in pose(tt,0)],rimx(tt,0))
        check(frame,[0,2.2,3.0]); T=[0,1.3,1.95,2.3,2.55,2.9,3.15,3.6,4.2,5.0,6.4,6.9,7.6,8.4,9.0,10]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[800:1200],(540,200),interpolation=cv2.INTER_AREA) for x in T[j:j+2]]) for j in range(0,16,2)])).save("z.png")
    elif sys.argv[1]=="f": Image.fromarray(frame(float(sys.argv[2]))).save("f.png")
    else: run(frame,"cake.wav","last-slice-mice.mp4")

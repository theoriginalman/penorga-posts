"""Thinking too deeply: a magnifying glass burns the daisy it studies, then a new one grows. Needs lens_plate.py run first."""
import sys; sys.path.insert(0,"../toolkit")
from base import *
from book_page import still
OUT="Penorga_Thinking_Too_Deeply"
K=952/1310; PX,PY,PW,PH=64,548,952,635
LUT=np.array([255*(i/255)**.86 for i in range(256)],np.float32)
lut=lambda a:np.interp(a,np.arange(256),LUT).astype(np.float32)
def load(p):
    im=Image.open(p).convert("RGB").crop((0,20,1310,894)).resize((PW,PH),Image.LANCZOS); return lut(np.asarray(im,np.float32))
CL=load("lens_clean.png"); RAW=lut(np.asarray(Image.open("lens_raw.png").convert("RGB"),np.float32))
PAGE=np.asarray(Image.open(OUT+".png").convert("RGB")).copy()
yy,xx=np.mgrid[0:PH,0:PW].astype(np.float32); RX,RY=(xx+.5)/K,(yy+.5)/K+20      # raw painting coordinates of every pixel
g=lambda cx,cy,sx,sy:np.exp(-((RX-cx)/sx)**2-((RY-cy)/sy)**2)
# ---- light off version of the room
wl=cv2.GaussianBlur(CL,(0,0),22); tgt=np.array([44,31,19],np.float32)
wall=np.clip(1-g(1100,300,0.1,.1),0,1)*sm(660,560,RY)*sm(700,480,RX+RY*.55)
stand=np.zeros((PH,PW),np.float32)
for poly in ([[300,310],[350,330],[470,200],[430,160]],[[270,310],[360,310],[360,480],[275,480]],[[298,470],[346,470],[350,660],[290,660]],[[190,640],[460,640],[460,820],[190,820]]):
    cv2.fillPoly(stand,[np.int32([[(x)*K,(y-20)*K] for x,y in poly])],1.)
cv2.ellipse(stand,(int(594*K),int(143*K)),(int(130*K),int(90*K)),-56,0,360,1.,-1); stand=cv2.GaussianBlur(stand,(0,0),2)
r_=np.minimum(1,(tgt/np.maximum(wl,1)))
OFF=CL*(1-wall[...,None]*(1-stand[...,None])*(1-r_))
glare=g(634,212,46,46)[...,None]; OFF=OFF*(1-.62*glare)*(1-.22*stand[...,None])
CL=CL.astype(np.float32); OFF=OFF.astype(np.float32)
pot=np.zeros((PH,PW),np.float32); cv2.fillPoly(pot,[np.int32([[x*K,(y-20)*K] for x,y in ([918,656],[925,700],[932,705],[948,812],[1005,821],[1066,812],[1086,702],[1093,696],[1097,656],[1060,647],[1005,644],[950,647])])],1.); pot=cv2.GaussianBlur(pot,(0,0),1.1)
soil=cv2.GaussianBlur(((((RX-1007)/86)**2+((RY-655)/11)**2)<1).astype(np.float32),(0,0),1)
table=sm(738,775,RY)
rng=np.random.default_rng(12)
def fbm(s): 
    n=sum(cv2.GaussianBlur(rng.normal(size=(PH,PW)).astype(np.float32),(0,0),k)*k for k in s); return n/n.std()
paint=fbm((1.2,3,7))
# ---- the light
LC=np.array([616.,198.]); FP=np.array([940.,400.]); f0=float(np.hypot(*(FP-LC))); th0=math.degrees(math.atan2(*(FP-LC)[::-1]))
def theta(t):
    return 61-(61-th0)*float(np.interp(t,[0,.3,3.7,12],[0,0,1,1]) if 0 else sm(.1,3.75,t)**.92) - 13*float(sm(6.7,8.9,t))
inten=lambda t:float(sm(.25,1.6,t)*(1-sm(6.8,7.9,t)))
def light(t):
    """cone in the air (alpha), light landing on things (gain), focus point"""
    I=inten(t)
    if I<=0: return None
    f0=378+46*float(sm(4.3,6.6,t)); a=math.radians(theta(t)); d=np.array([math.cos(a),math.sin(a)]); F=LC+f0*d
    A,B=np.array([684,128.]),np.array([548,268.]); q=np.array([-d[1],d[0]])
    u=(RX-LC[0])*d[0]+(RY-LC[1])*d[1]; v=(RX-LC[0])*q[0]+(RY-LC[1])*q[1]; u=u/f0
    half=abs((A-B)@q)/2; w=np.maximum(half*np.abs(1-u),2.2)
    e=np.clip((1.12-np.abs(v)/w)/.5,0,1); prof=e*e*(3-2*e)
    hit=float(sm(3.2,3.8,t))
    dens=np.minimum(.085+1.5/w,.62)*np.where(u>1,np.exp(-(np.maximum(u-1,0))*2.2)*(1-hit),1)
    # leaves the glass: starts at the lens face
    face=(RX-LC[0])*.80+(RY-LC[1])*.60; start=np.clip((face-30)/26,0,1)
    air=prof*dens*start*(1+.10*paint)*(1-pot)*(1-sm(760,800,RY))
    land=np.exp(-(v/np.maximum(half*np.abs(1-u)*.75,6))**2)*np.clip(.9*20/np.maximum(half*np.abs(1-u),13),0,1.6)*(u>.9)*(1-hit*(1-np.exp(-np.maximum(u-1.06,0)*30)))
    return I,F,np.clip(air*I,0,.9),land*I
# ---- plant, painted with small patches of colour on a 4x canvas
QX,QY,QW,QH,S=600,180,260,320,4
def cv(p): return np.stack([((p[...,0])*K-QX)*S,((p[...,1]-20)*K-QY)*S],-1)
STEM=np.array([[1007,656],[1007.4,630],[1007.5,605],[1009.5,555],[1007.5,517],[1002.5,487],[995,455]],np.float64)
def spline(P,n):
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(P,axis=0).T))]; from scipy.interpolate import CubicSpline
    s=np.linspace(0,d[-1],n); return CubicSpline(d,P)(s),d[-1]
SP,SL=spline(STEM,61)
ang0=np.arctan2(*np.diff(SP,axis=0).T[::-1]); ds=SL/60
def stem_pts(L,wilt,sway=0):
    s=np.linspace(0,1,60); a=ang0+wilt*2.75*np.clip((s-.12)/.88,0,1)**1.35*1.0+sway*s
    step=ds*L*(1-.30*wilt); P=np.zeros((61,2)); P[0]=SP[0]
    if L<1:        # growing: the finished curve, only as far as it has reached
        i=np.linspace(0,60*L,61); P=np.stack([np.interp(i,np.arange(61),SP[:,k]) for k in (0,1)],1); a=np.interp(np.linspace(0,59*L,60),np.arange(60),ang0); return P,a
    P[1:,0]=P[0,0]+np.cumsum(np.cos(a))*step; P[1:,1]=P[0,1]+np.cumsum(np.sin(a))*step; return P,a
N=19; R=np.random.default_rng(8); NU,NV=16,9
TH=(np.arange(N)+R.uniform(-.22,.22,N))/N*TAU; LEN=R.uniform(43,53,N); WID=R.uniform(7.2,9.0,N); LIFT=R.uniform(-.14,.10,N); TW=R.uniform(-.25,.25,N)
def sn(shape,k):
    z=cv2.GaussianBlur(R.normal(size=shape).astype(np.float32),(0,0),sigmaX=k[1],sigmaY=k[0]); return z/z.std()
STR=np.stack([sn((NU,NV),(5,.55))*.5+sn((NU,NV),(1.2,.9))*.35 for _ in range(N)])      # brush streaks along each petal
RAG=np.stack([sn((NU,NV),(1.5,1.3)) for _ in range(N)]); CUR=R.uniform(.7,1.5,N)*np.where(R.random(N)<.25,-1,1)
SEPT=np.arange(11)/11*TAU+.2
roll=math.radians(-15); EL=(.66,.75)
HIT=math.radians(152)     # where on the head the light lands (image angle, y up)
ad=np.abs((TH-HIT+math.pi)%TAU-math.pi)/math.pi; B0=4.0+2.25*ad**.85+R.uniform(-.12,.12,N); BD=R.uniform(1.25,1.7,N)
def quads(img,em,V,C,E,keep,dep):
    """V [m,4,2] C [m,3] E [m,3]"""
    o=np.argsort(dep,kind="stable"); P=np.round(V*16).astype(np.int32)
    for i in o:
        if keep[i]:
            c=C[i]; cv2.fillConvexPoly(img,P[i],(float(c[0]),float(c[1]),float(c[2]),255.),cv2.LINE_8,4); 
            if E[i].any(): cv2.fillConvexPoly(em,P[i],tuple(map(float,E[i])),cv2.LINE_8,4)
def petals(img,em,C,rot,size,openn,p,side,kind="petal",dry=0.,pl=1.):
    n=N if kind=="petal" else 11; th=TH if kind=="petal" else SEPT; s=np.linspace(0,1,NU+1); v=np.linspace(-1,1,NV+1)
    front=np.sin(th)<0; idx=np.where(front if side=="front" else ~front)[0]
    Vs=[];Cs=[];Es=[];Ks=[];Ds=[]
    for i in idx:
        if kind=="petal":
            L,W0=LEN[i],WID[i]; f=1.42-1.58*p[i]; burnt=np.clip((s-f)/.35,0,1)
            phi=(1-openn)*(1.02+1.05*s)+LIFT[i]*openn-.32*s*openn
            phi=phi+CUR[i]*1.9*np.cumsum(burnt)/NU*1.6+p[i]*.35
            stp=L/NU*pl*(1-.42*burnt)*(.62+.38*openn if openn<1 else 1); r0=19*(.45+.55*openn)
        else:
            L,W0=25*(1-.72*float(sm(.12,.55,openn))),8.2; f=9; burnt=0*s; phi=(1-openn)*(1.0+1.0*s)-.9*openn; stp=np.full(NU+1,L/NU); r0=10
        rr=r0+np.r_[0,np.cumsum(np.cos(phi[1:])*stp[1:])]; hh=(3 if kind=="petal" else -7)+np.r_[0,np.cumsum(np.sin(phi[1:])*stp[1:])]
        w=W0*(.42+.58*np.clip(s/.62,0,1))*np.sqrt(np.clip(1-(np.clip(s-.62,0,1)/.385)**2.4,0,1))*(1-.45*burnt)*(.6+.4*openn)
        if kind!="petal": w=W0*np.sin(np.pi*np.clip(s*.8+.2,0,1))**.8
        tw=TW[i]*s+burnt*.9*CUR[i]
        a=w[:,None]*v[None]; X=rr[:,None]*math.cos(th[i])-a*np.cos(tw)[:,None]*math.sin(th[i]); Y=rr[:,None]*math.sin(th[i])+a*np.cos(tw)[:,None]*math.cos(th[i])
        Z=hh[:,None]+a*np.sin(tw)[:,None]+(v[None]**2)*w[:,None]*(.22+.5*burnt[:,None])
        ix=X; iy=-(Y*EL[0]+Z*EL[1]); dp=-Y*EL[1]+Z*EL[0]
        c_,s_=math.cos(roll+rot),math.sin(roll+rot); P=np.stack([C[0]+size*(ix*c_-iy*s_),C[1]+size*(ix*s_+iy*c_)],-1); P3=np.dstack([P,dp*size])
        q=cv(P); V=np.stack([q[:-1,:-1],q[1:,:-1],q[1:,1:],q[:-1,1:]],2).reshape(-1,4,2)
        nrm=np.cross(P3[1:,:-1]-P3[:-1,1:],P3[1:,1:]-P3[:-1,:-1]); nl=np.linalg.norm(nrm,axis=2)+1e-6; nrm/=nl[...,None]; nrm*=np.sign(nrm[...,2:]+1e-9)
        lam=np.clip(nrm@np.array([-.42,-.50,.76]),0,1); sc=(s[:-1]+s[1:])/2
        if kind=="petal":
            base=np.array([206,193,166],np.float32)*(.56+.44*lam[...,None])*(1+.125*STR[i][...,None])*(.66+.34*np.clip(sc/.3,0,1))[:,None,None]
            edge=1-.16*np.abs(np.linspace(-1,1,NV))**4; base*=edge[None,:,None]
            base=base*(1-.35*dry)*np.array([1,1-.10*dry,1-.30*dry])
            d=sc[:,None]-f+.05*RAG[i]
            br=lambda lo,hi:np.clip((d-lo)/(hi-lo),0,1)[...,None]
            col=base*(1-br(-.34,-.12))+np.array([176,128,66])*(.6+.5*lam[...,None])*br(-.34,-.12)
            col=col*(1-br(-.14,-.02))+np.array([82,42,18])*br(-.14,-.02)
            col=col*(1-br(-.02,.08))+np.array([44,32,23])*(.55+1.25*lam[...,None]**2)*(1+.2*STR[i][...,None])*br(-.02,.08)
            live=float(sm(0,.12,p[i])*(1-sm(.86,1,p[i]))); E=np.exp(-((d-.0)/.042)**2)[...,None]*np.array([255,122,30])*live*(.75+.35*RAG[i][...,None].clip(-1,1))
            keep=d<.62+.10*RAG[i]
        else:
            col=(np.array([86,98,42],np.float32)*(1-dry)+np.array([60,42,25])*dry)*(.45+.65*lam[...,None]); E=np.zeros_like(col); keep=np.ones((NU,NV),bool)
        Vs.append(V);Cs.append(col.reshape(-1,3));Es.append(np.clip(E,0,255).reshape(-1,3));Ks.append(keep.ravel()); Ds.append(np.full(NU*NV,dp[NU//2].mean())+np.repeat(np.arange(NU),NV)*1e-4)
    if Vs: quads(img,em,np.concatenate(Vs),np.concatenate(Cs),np.concatenate(Es),np.concatenate(Ks),np.concatenate(Ds))
# disc and leaves are cut from the painting itself
def cut(box,mask): x0,y0,x1,y1=box; return np.dstack([RAW[y0:y1,x0:x1],mask*255]).astype(np.float32),x0,y0
dm=np.zeros((60,70),np.float32); cv2.ellipse(dm,((984.5-950)*1.,(421.5-392)*1.),(46,32),-15,0,360,1.,-1) if 0 else cv2.ellipse(dm,((34.5,29.5),(45,31),-15),1.,-1)
DISC=cut((950,392,1020,452),cv2.GaussianBlur(dm,(0,0),.7))
def leafcut(box,):
    x0,y0,x1,y1=box; a=RAW[y0:y1,x0:x1]; gsc=a[...,1]-a[...,2]*1.0; m=((a[...,1]>47)&(gsc>14)&(a[...,1]>a[...,0]*.93)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); _,l,st,_=cv2.connectedComponentsWithStats(m); m=(l==1+np.argmax(st[1:,4])).astype(np.float32)
    return cut(box,np.clip(cv2.GaussianBlur(m,(0,0),.8)*1.3-.15,0,1))
LL=leafcut((924,560,1006,632))
_m=np.zeros(LL[0].shape[:2],np.float32); cv2.polylines(_m,[np.int32([[(993.5-924)*16,(601-560)*16],[(999-924)*16,(613-560)*16],[(1003.5-924)*16,(627-560)*16]])],False,1.,2,cv2.LINE_AA,4); _m=np.clip(cv2.GaussianBlur(_m,(0,0),.5),0,1)[...,None]
LL[0][...,:3]=LL[0][...,:3]*(1-_m)+np.array([92,96,42],np.float32)*_m; LL[0][...,3:]=np.maximum(LL[0][...,3:],_m*255); LR=leafcut((1012,508,1086,582)); 
def put(img,spr,anchor,to,scale,rot,tint=(1,1,1),sq=1.):
    a,x0,y0=spr; c,s=math.cos(rot)*scale,math.sin(rot)*scale; k=S*K
    A=np.array([[c,-s*sq],[s,c*sq]]); o=np.array([x0+.5-anchor[0],y0+.5-anchor[1]]); T=(A@o+np.array(to)); M=np.array([[A[0,0]*k,A[0,1]*k,(T[0]*K-QX)*S],[A[1,0]*k,A[1,1]*k,((T[1]-20)*K-QY)*S]])
    b=a.copy(); b[...,:3]*=np.array(tint); b[...,:3]*=b[...,3:]/255
    w=cv2.warpAffine(b,M,(QW*S,QH*S),flags=cv2.INTER_CUBIC,borderValue=0); al=np.clip(w[...,3:]/255,0,1); img[...,:3]=img[...,:3]*(1-al)+np.clip(w[...,:3],0,255); img[...,3:]=img[...,3:]*(1-al)+al*255
DUST=np.random.default_rng(5)
CR=cv2.resize(DUST.random((QH//2,QW//2)).astype(np.float32),(QW*S,QH*S),interpolation=cv2.INTER_CUBIC)*.55+cv2.resize(DUST.random((QH,QW)).astype(np.float32),(QW*S,QH*S),interpolation=cv2.INTER_LINEAR)*.45
CY=np.linspace(0,1,QH*S,dtype=np.float32)[:,None]
def plant(L=1.,size=1.,openn=1.,p=None,wilt=0.,dry=0.,leaf=(1.,1.),burn=0.,crumb=0.,pl=1.):
    img=np.zeros((QH*S,QW*S,4),np.float32); em=np.zeros((QH*S,QW*S,3),np.float32); p=np.zeros(N) if p is None else p
    P,a=stem_pts(L,wilt); n=len(P)-1; s=np.linspace(0,1,n+1)
    tn=np.stack([-np.sin(np.r_[a,a[-1]]),np.cos(np.r_[a,a[-1]])],1); w=(3.9-.9*s+1.6*np.exp(-((s-1)/.05)**2))*(.55+.45*L)*(1-.42*dry); 
    def leaves():
        for spr,anc,fr,k,sgn in ((LL,(1001,624),.18,leaf[0],-1),(LR,(1013,574),.40,leaf[1],1)):
            if k<=.02: continue
            i=min(n,int(fr/ max(L,.01)*n)) if L<1 else int(fr*n); q=P[i]; base=(q[0]+(anc[0]-SP[int(fr*60)][0]),q[1]+(anc[1]-SP[int(fr*60)][1])) if wilt==0 else (q[0]+sgn*1.5,q[1])
            put(img,spr,anc,base,k*(1-.25*dry),sgn*(1.35*dry)+(-sgn*.9*(1-k)),(1+.25*dry,1-.30*dry,1-.35*dry),1-.45*dry)
    leaves()
    M=7; vv=np.linspace(-1,1,M+1); G=P[:,None]+tn[:,None]*(w[:,None]*vv[None])[...,None]; q=cv(G); V=np.stack([q[:-1,:-1],q[1:,:-1],q[1:,1:],q[:-1,1:]],2).reshape(-1,4,2)
    vm=(vv[:-1]+vv[1:])/2; lit=.55+.75*np.exp(-((vm+.0*1)-(.45))**2/.18); col=(np.array([100,106,44])*(1-dry)+np.array([88,62,34])*dry)[None,None]*lit[None,:,None]*(.72+.28*s[:-1])[:,None,None]*(1+.07*np.sin(np.arange(n)*2.1)[:,None,None])
    quads(img,em,V,col.reshape(-1,3),np.zeros((n*M,3)),np.ones(n*M,bool),np.repeat(np.arange(n),M))
    tip=P[-1]; rot=(a[-1]-ang0[-1]) if wilt>0 else (a[-1]-ang0[-1])*.6; off=np.array([984.5-SP[-1][0],424-SP[-1][1]]); c,s_=math.cos(rot),math.sin(rot); C=tip+size*np.array([c*off[0]-s_*off[1],s_*off[0]+c*off[1]])
    bud=1-openn; dy=max(dry,burn)
    e1=np.array([math.sin(rot),-math.cos(rot)]); k=np.linspace(0,1,9)[:,None]; Q=tip*(1-k)+(C-e1*3*size)*k; nn=np.array([-(C-tip)[1],(C-tip)[0]])/max(np.hypot(*(C-tip)),1e-3); ww=w[-1]*(1-k)+k*11*size*(1-.3*dry)
    GG=Q[:,None]-nn*(ww*vv[None])[...,None]; q=cv(GG); V=np.stack([q[:-1,:-1],q[1:,:-1],q[1:,1:],q[:-1,1:]],2).reshape(-1,4,2)
    quads(img,em,V,np.repeat(((np.array([84,92,40])*(1-dy)+np.array([74,50,28])*dy)[None]*lit[:,None])[None],8,0).reshape(-1,3),np.zeros((8*M,3)),np.ones(8*M,bool),np.arange(8*M))
    petals(img,em,C,rot,size,openn,p,"back","sepal",dy)
    petals(img,em,C,rot,size,openn,p,"back",dry=dry,pl=pl)
    if openn>.25: put(img,DISC,(984.5,421.5),C,size*(.62+.38*openn),rot,tuple(np.array([1,1,1])*(1-.80*burn)+np.array([.05,.0,.0])*burn))
    petals(img,em,C,rot,size,openn,p,"front",dry=dry,pl=pl)
    petals(img,em,C,rot,size,openn,p,"front","sepal",dy) if bud>.45 else None
    if crumb>0:
        y=(CY*QH*1.0-10)/(QH-40); k=np.clip((CR*.55+(1-np.clip((((np.linspace(0,QH,QH*S)/1.0+QY)/K+20)-430)/235,0,1)[:,None]).astype(np.float32)*.0+.25)-crumb*1.05+.0,-1,1)
        k=np.clip(k/.05,0,1); img[...,3]*=k; img[...,:3]*=k[...,None]; em*=k[...,None]
    a_=cv2.resize(img,(QW,QH),interpolation=cv2.INTER_AREA); e_=cv2.resize(em,(QW,QH),interpolation=cv2.INTER_AREA); al=a_[...,3:]/255
    # img colours are not premultiplied where drawn by patches: edges come from area averaging over zeros, so they already are
    return a_[...,:3],al,e_
FRESH=plant()
# ash falling from the burnt head
AR=np.random.default_rng(21); NA=46; AT=AR.uniform(5.0,10.1,NA); AX=AR.normal(0,17,NA); AS=AR.uniform(.7,1.6,NA); AW=AR.uniform(0,TAU,NA); AV=AR.uniform(55,95,NA)
def ash(im,t,hd):
    for i in range(NA):
        a=t-AT[i]
        if a<=0: continue
        x0,y0=hd(AT[i]); x=x0+AX[i]+5*math.sin(3.1*a+AW[i]); y=y0+8+AV[i]*a+18*a*a; land=656+AR_land[i]
        if y>land:
            a2=a-0; y=land; k=1-float(sm(10.4,11.4,t))
        else: k=float(sm(0,.12,a))
        if abs(x-1007)>84 and y>=land: continue
        if k<=0: continue
        cx,cy=x*K,(y-20)*K; X0,Y0=int(cx)-3,int(cy)-3
        u=np.arange(7); G=np.exp(-((u[None]+X0+.5-cx)**2+((u[:,None]+Y0+.5-cy)*(1.3+.6*math.sin(7*a+AW[i])))**2)/(2*(.55*AS[i])**2))[...,None]*.85*k
        im[Y0:Y0+7,X0:X0+7]=im[Y0:Y0+7,X0:X0+7]*(1-G)+np.array([58,48,40],np.float32)*G
AR_land=AR.uniform(-6,6,NA)
# smoke: a thin line that rises, wavers and spreads
def smoke(t):
    o=np.zeros((PH,PW),np.float32); a=np.arange(0,3.6,.0035)
    for j,(sx,sy,t0,t1,st) in enumerate(((None,0,3.9,7.9,1.),(1,0,5.7,9.4,.8))):
        te=t-a; e=sm(t0,t0+.5,te)*(1-sm(t1-1.1,t1,te))*st
        if e.max()<=0: continue
        if sx is None: q=sm(4.3,6.6,te); sx,sy=938+30*q,396+8*q
        else:
            h=np.array([head(z) for z in np.linspace(t-3.6,t,40)]); zz=np.linspace(t-3.6,t,40); sx=np.interp(te,zz,h[:,0])+14*(1-sm(6.9,8.2,te)); sy=np.interp(te,zz,h[:,1])-3
        for k in range(4):
            A=3.2*a+7.5*a**1.6; x=sx+A*(np.sin(3.3*te+j*1.9+.25*k*a)+.5*np.sin(7.4*te+1.1*j+k*.5*a))+(k-1.5)*(.5+3.4*a)*np.sin(1.7*te+k)+6*a
            y=sy-88*a+7*a*np.sin(6.1*te+j+k*.4)
            X,Y=x*K-.5,(y-20)*K-.5
            for lo,hi,sg in ((0,.6,.6),(.5,1.5,.95),(1.3,2.5,1.8),(2.2,3.6,3.6)):
                w=e*sm(lo-.01 if lo else -1,lo+.12,a)*(1-sm(hi-.2,hi,a))*np.exp(-a*.62)*sm(0,.06,a)
                m=(w>1e-4)&(Y>1)&(Y<PH-2)&(X>1)&(X<PW-2)
                if not m.any(): continue
                l=np.zeros_like(o); xi,yi=X[m].astype(int),Y[m].astype(int); fx,fy=X[m]-xi,Y[m]-yi
                for dx,wx in ((0,1-fx),(1,fx)):
                    for dy,wy in ((0,1-fy),(1,fy)): np.add.at(l,(yi+dy,xi+dx),w[m]*wx*wy)
                o+=cv2.GaussianBlur(l,(0,0),sg)
    return 1-np.exp(-o*.30)
def head(t):
    P,a=stem_pts(1.,wilt(t)); r=a[-1]-ang0[-1]; ox,oy=984.5-SP[-1][0],424-SP[-1][1]-8; return P[-1][0]+math.cos(r)*ox-math.sin(r)*oy,P[-1][1]+math.sin(r)*ox+math.cos(r)*oy
wilt=lambda t:float(sm(6.9,9.3,t)); 
def frame(t):
    t=t%DUR; I=inten(t); amb=.30+.70*float(sm(0,1.8,t)*(1-sm(7.0,9.6,t)))
    im=OFF*(1-amb)+CL*amb; L=light(t)
    gain=None
    if L is not None:
        gain=L[3]; k=np.maximum(pot*(RY>640),table*(1-pot))*gain; im=im*(1+1.9*k[...,None]*np.array([1.05,.98,.80]))
    reg=(slice(QY,QY+QH),slice(QX,QX+QW)); glow=np.zeros((PH,PW,3),np.float32)
    def lay(pl,sh=1.):
        nonlocal im
        c,al,e=pl; r=im[reg]
        if gain is not None: c=c*(1+.95*gain[reg][...,None]*np.array([1.05,.98,.82]))
        r=r*(1-al)+c*sh; im[reg]=r+e*.9; glow[reg]+=e
    if t<3.9 or t>=11.82: lay(FRESH)
    else:
        if t<10.7:
            p=np.clip((t-B0)/BD,0,1); p=p*p*(3-2*p)*.5+p*.5; b=float(sm(4.7,6.9,t)); w=wilt(t); dr=float(sm(6.4,8.8,t))
            lay(plant(p=p,wilt=w,dry=dr,burn=b,crumb=float(sm(8.6,10.6,t))))
        if t>8.8:
            u=(t-8.8)/(11.82-8.8); L_=float(1-(1-np.clip(u/.86,0,1))**2.2); L_=max(.02,min(1,L_*float(sm(-.25,.25,u))))
            op=float(sm(.52,1.0,u)); sz=float(.22+.78*sm(.15,.95,u)); pl=float(.25+.75*sm(.28,.66,u))
            lf=(float(sm(.22,.80,u)),float(sm(.40,.92,u)))
            lay(plant(L=L_,size=sz,openn=op,leaf=lf,pl=pl))
    im=im.astype(np.float32)
    # the foot of the stem sits in the soil
    if 5<t<11.6: ash(im,t,head)
    if L is not None:
        _,F,air,_=L; o=255-(255-im)*(1-air[...,None]*np.array([1.,.85,.62],np.float32)); im=o
        h=float(sm(3.0,4.0,t)); r2=(RX-F[0])**2+(RY-F[1])**2; fl=(1+.05*math.sin(9.1*t)+.04*math.sin(14.7*t))*I
        im=255-(255-im)*(1-np.clip(((.25+.75*h)*np.exp(-r2/22)*.95+h*(.34*np.exp(-r2/420)+.13*np.exp(-r2/5200)))*fl,0,1)[...,None]*np.array([1.,.84,.55],np.float32))
    if glow.any(): im=im+cv2.GaussianBlur(glow,(0,0),5)*.55+cv2.GaussianBlur(glow,(0,0),16)*.5
    if 3.8<t<11.9:
        s=smoke(t)[...,None]; im=im*(1-s*.62)+np.array([176,166,152],np.float32)*s*.62
    out=PAGE.copy(); out[PY:PY+PH,PX:PX+PW]=np.clip(im+.5,0,255).astype(np.uint8); return out
if __name__=="__main__":
    m=sys.argv[1]
    if m=="p":
        T=[float(x) for x in sys.argv[2:]]; F_=[frame(t) for t in T]
        Image.fromarray(np.vstack([np.hstack([f[548:1183,64:1016] for f in F_[i:i+2]]) for i in range(0,len(T)//2*2,2)])).save("z.png")
        Image.fromarray(np.vstack([np.hstack([cv2.resize(f[720:1050,650:950],None,fx=2.2,fy=2.2,interpolation=cv2.INTER_CUBIC) for f in F_[i:i+3]]) for i in range(0,len(T)//3*3,3)])).save("e.png")
    if m=="r":
        check(frame,[0,2,3.6,4.6,5.6,6.8,8.4,10,11.2]); run(frame,"lens.wav",OUT+".mp4",crf=6)

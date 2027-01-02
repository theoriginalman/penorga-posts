"""Penorga: "Three may keep a secret, if two of them are dead." Benjamin Franklin.   Framed oil painting.
Three candles. The tall one leans left and whispers, leans right and whispers; then the two listeners go out. It burns on alone, and they catch again.
The flames are the painted ones, lifted off the wall, bent along a curve. Each candle owns a share of the painted light, so the room darkens by itself.
python secret.py p T...  (grid)  |  python secret.py z T...  (close-ups)  |  secret_render.py exports.   Needs raw.png (the painting)."""
import os,sys
sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
import book_page
X0,Y0,FW,FH=64,548,952,635; CX0,CY0,CW,CH=192,158,1140,760; CROP=(CX0,CY0,CX0+CW,CY0+CH)
if not os.path.exists("page.png"): book_page.still("raw.png",CROP,["Three may keep a secret,","if two of them are dead."],"Benjamin Franklin","page.png",1.,232)
PAGE=np.asarray(Image.open("page.png").convert("RGB")).copy(); RAW=np.asarray(Image.open("raw.png").convert("RGB"),np.float32)[CY0:CY0+CH,CX0:CX0+CW].copy()
bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s); yy,xx=np.mgrid[0:CH,0:CW].astype(np.float32); yy+=CY0; xx+=CX0
WK=[(514.5,527.),(762.,437.),(1012.,524.)]; TOP=[434.,341.,431.]          # wick foot, flame tip
WAX=[(482,547,527),(728,797,435),(979,1044,523)]
# ---- lift the painted flames off the wall
mask=np.zeros((CH,CW),np.uint8)
for (x,y),t in zip(WK,TOP): cv2.ellipse(mask,(int(x-CX0),int((y+t)/2-6-CY0)),(24,int((y-t)/2+9)),0,0,360,255,-1)
for x,y in WK: mask[int(y-CY0)-5:]=np.where(np.abs(xx[int(y-CY0)-5:]-x)<40,0,mask[int(y-CY0)-5:])
WALL=cv2.inpaint(RAW.astype(np.uint8),mask,7,cv2.INPAINT_TELEA).astype(np.float32); m_=bl(mask/255.,2)[...,None]; tex=RAW-bl(RAW,3); WALL=WALL*(1-m_)+(bl(WALL,7)+np.roll(tex,118,1)*.8)*m_
SP=[]; PH_,PW_=150,72
for (x,y),t in zip(WK,TOP):
    gy,gx=np.mgrid[0:PH_,0:PW_].astype(np.float32); sx,sy=x-PW_/2+gx-CX0,y+8-PH_+gy-CY0
    f=np.clip(cv2.remap(RAW-WALL,sx,sy,cv2.INTER_CUBIC),0,255); r=np.hypot((gx-PW_/2)/19,(gy-(PH_-8-(y-t)*.5))/((y-t)*.5+12)); f*=(1-sm(.75,1.,r))[...,None]; SP.append((f,y-t))
# ---- who lights what
AMB=.10; d=[np.hypot(xx-x,(yy-(y-48))*.92) for x,y in WK]; W_=[(1+3*np.exp(-(q/70)**2))/(q*q+105.**2) for q in d]; LUM=bl(RAW.mean(2),.7)
tb=sm(880,905,yy)
for j,(x,y) in enumerate(WK): W_[j]=W_[j]*(1+tb*14*np.exp(-((xx-x)/62)**2))
S_=sum(W_); SHR=[w/S_*(1-AMB) for w in W_]
for j,(a,b,top) in enumerate(WAX):      # on a candle: its own flame through the wax, and its neighbours from the side
    c=(a+b)/2; hw=(b-a)/2; box=bl(((xx>a-9)&(xx<b+9)&(yy>top-6)&(yy<692)).astype(np.float32),1.5); wax=box*np.maximum(sm(38,74,LUM),bl(((xx>a+5)&(xx<b-5)&(yy>top+4)&(yy<690)).astype(np.float32),2))
    hb=np.interp(yy,[690,694,712,760,770,790,812,818,838,850,870,884,888],[54,54,34,33,22,22,42,113,113,104,72,40,0]); br=bl(((np.abs(xx-c)<hb)&(yy>=690)&(yy<888)).astype(np.float32),2.2)
    hn=np.where(yy<692,hw,np.where(yy<812,np.maximum(hb*.85,18),105)); nx=np.clip((xx-c)/hn,-1,1); oth=[]
    for i in range(3):
        if i==j: continue
        far=abs(i-j); s=np.sign(WK[i][0]-c); k=(.40 if far==1 else .15)*(.55 if j==1 else 1.)
        dr=np.clip(.30+.95*nx*s,.05,1.15); dr=dr*.85+.10; oth.append((i,k*dr*(1-.25*sm(560,690,yy)*(yy<692))))
    m=np.clip(wax+br*(1-wax),0,1); own=1-AMB-sum(o for _,o in oth)
    SHR[j]=SHR[j]*(1-m)+own*m
    for i,o in oth: SHR[i]=SHR[i]*(1-m)+o*m
SH=[w[...,None].astype(np.float32) for w in SHR]
# ---- time
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
tt_=lambda t:TAU*t/DUR
def wob(t,p,n=(5,11,17,29)): return sum(a*math.sin(k*tt_(t)+p*(i+1.7)) for i,(k,a) in enumerate(zip(n,(.5,.3,.22,.12))))
LEAN=[lambda t:key(t,[(0,0),(.9,0),(1.9,27),(2.9,25),(3.7,0),(12,0)]),
      lambda t:key(t,[(0,0),(.5,0),(1.5,-31),(2.55,-29),(3.5,31),(4.3,29),(5.0,0),(12,0)]),
      lambda t:key(t,[(0,0),(2.9,0),(3.8,-27),(4.5,-25),(5.2,0),(12,0)])]
def whisper(t): return max(pulse(t,1.35,1.65,2.35,2.65),pulse(t,3.4,3.7,4.2,4.5))
OUTS=[(5.3,6.3),None,(6.45,7.45)]; INS=[(9.75,10.9),None,(10.15,11.3)]
def life(i,t):
    "0 = out, 1 = burning"
    if OUTS[i] is None: return 1.
    a,b=OUTS[i]; c,e=INS[i]
    if t<a: return 1.
    if t<b:
        u=(t-a)/(b-a); return key(u,[(0,1),(.27,.55),(.50,.80),(.84,.13),(1,0)])
    if t<c: return 0.
    u=(t-c)/(e-c); return float(np.clip(sm(0,1,u)+.13*math.sin(u*math.pi)*math.sin(u*TAU*1.6),0,1.1)) if u<1 else 1.
def ember(i,t):
    if OUTS[i] is None: return 0.
    a,b=OUTS[i]; c,e=INS[i]; g=float(sm(a+.3,b,t)*(1-sm(c+.1,c+.5,t))); return g*(.50+.5*math.exp(-max(t-b,0)/.7)+.10*wob(t,3.1+i)+.75*float(sm(c-.7,c,t)))
def flame(i,t):
    L=life(i,t); calm=.35 if (i==1 and 7.3<t<9.9) else 1.; calm=1-.72*float(pulse(t,6.9,7.6,9.5,10.1)) if i==1 else 1.
    f=wob(t,1.3+2.1*i)*calm; wh=whisper(t) if i==1 else 0.
    tall=1+.045*f+(.10*math.sin(36*tt_(t))+.07*math.sin(53*tt_(t)))*wh*.8
    if i==1: tall+=.13*pulse(t,6.9,7.7,9.3,10.4)-.05*pulse(t,5.5,5.8,6.1,6.5)
    th=LEAN[i](t)+2.2*wob(t,4.+i,(3,7,13,23))*calm+2.5*math.sin(41*tt_(t))*wh
    return L,1.16*tall*(.16+.84*L),.62+.38*L**.6+.03*f,th
def draw(img,i,t):
    L,hs,ws,th=flame(i,t)
    if L<=.004: return
    f,H0=SP[i]; x,y=WK[i]; ws*=1.10; y0=int(y-CY0)-165; x0=int(x-CX0)-95; gy,gx=np.mgrid[y0:y0+172,x0:x0+190].astype(np.float32); px=gx+CX0-x; py=y-9-(gy+CY0)      # the bend begins at the wick's tip
    Hh=H0*hs; an=math.radians(th); n=40; s=np.linspace(0,1.5,n); ang=an*np.clip(s,0,1.5)**.75*1.25; cx=np.r_[0,np.cumsum(np.sin(ang[1:]))]*(s[1]*Hh); cy=np.r_[0,np.cumsum(np.cos(ang[1:]))]*(s[1]*Hh)
    wave=.9*np.sin(s*5-9*tt_(t)*3+i)*s**1.5*min(1,L); cx=cx+wave
    u=np.clip(py/Hh,0,1.5)
    for _ in range(5):
        Px=np.interp(u,s,cx); Py=np.interp(u,s,cy); a=np.interp(u,s,ang); u=np.clip(u+((px-Px)*np.sin(a)+(py-Py)*np.cos(a))/Hh*.9,0,1.5)
    Px=np.interp(u,s,cx); Py=np.interp(u,s,cy); a=np.interp(u,s,ang); dn=(px-Px)*np.cos(a)-(py-Py)*np.sin(a)
    v=np.where(py<0,py,9*0+u*H0); q=cv2.remap(f,(PW_/2+dn/ws).astype(np.float32),(PH_-8-9-v).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
    q=np.clip(q,0,None)*(min(1,L*2.2)*1.10); b=np.clip(1-L*2.2,0,1)
    if b>0: q=q*(1-b*.9*np.clip(1-v/(H0*.45),0,1)[...,None]*np.array((.72,.42,-.1),np.float32))*(1-.15*b)*np.array((1,1-.16*b,1-.42*b),np.float32)
    R=img[y0:y0+172,x0:x0+190]; al=np.clip(q.max(2,keepdims=True)/255,0,1); R[:]=R*(1-.45*al)+q*(1-.0*al)
def wick(img,i,t):
    x,y=WK[i]; e=ember(i,t); L=life(i,t); x0,y0=int(x-CX0)-30,int(y-CY0)-45; S=4; m=np.zeros((60*S,60*S),np.uint8); P=np.array([(x-CX0-x0+dx,y-CY0-y0+dy) for dx,dy in ((0,3),(-.3,-4),(.3,-9),(1.8,-13.5))]); cv2.polylines(m,[np.round(P*S*16).astype(np.int32)],False,255,int(4.2*S),cv2.LINE_AA,4); m=cv2.resize(m,(60,60),interpolation=cv2.INTER_AREA)[...,None]/255.
    R=img[y0:y0+60,x0:x0+60]; k=.96*(1-.25*min(1,L)); R[:]=R*(1-m*k)+np.array((20,14,11),np.float32)*m*k
    if e>.01:
        gy,gx=np.mgrid[0:60,0:60]; r2=(gx-P[3][0])**2+(gy-P[3][1]-.5)**2; R+=e*(np.exp(-r2/5.5)[...,None]*np.array((255,112,34))+np.exp(-r2/95)[...,None]*np.array((74,24,5)))
# ---- smoke: a thin sheet carried by slow eddies, worked out once
def smoke(i):
    a,b=OUTS[i]; c=INS[i][0]; r=np.random.default_rng(20+i); E=210; K=44; AGE=3.4; n=int((c+.15-(a+.45))*E); te=a+.45+np.repeat(np.arange(n),K)/E; z=np.tile(np.linspace(-1,1,K),n); x=WK[i][0]+1.8+z*1.5+r.normal(0,.25,n*K); y=np.full(n*K,WK[i][1]-14.)+r.uniform(0,1.3,n*K)
    den=np.interp(te,[a+.45,b,b+.9,b+1.9,c-.3,c+.15],[0,1,.95,.48,.36,0]); dirn=np.sign(762-WK[i][0]); md=[(TAU/r.uniform(lo,hi),TAU/r.uniform(lo,hi)*r.choice((-1,1))*.8,r.uniform(0,TAU),r.uniform(.5,1.5)*r.choice((-1,1)),w) for lo,hi,w in ((230,300,30),(170,230,26),(110,150,17),(80,110,11),(60,80,3))]
    dt=1/60; out=np.zeros((int(AGE*30)+1,n*K,2),np.float32); xx_,yy_=x.copy(),y.copy()
    for k in range(int(AGE*60)+1):
        if k%2==0: out[k//2]=np.stack([xx_,yy_],1)
        h=WK[i][1]-yy_; g=sm(30,260,h)*1.5+.14*sm(8,70,h); T=te+k*dt; u=v=0
        for kx,ky,p,om,w in md:
            ph=kx*xx_+ky*(yy_+118*T)+p+om*T+z*(.42+.5*sm(60,300,h)); c_=np.cos(ph); u=u+w*c_*ky/abs(kx); v=v-w*c_*np.sign(kx)
        xx_=xx_+(u*g*1.9+dirn*15*sm(20,160,h)*(1-sm(200,330,h)))*dt; yy_=yy_-(95+92*sm(0,150,h)-v*g*.7)*dt
    return te,den,out,AGE
SMK={i:smoke(i) for i in (0,2)}
def fog(t):
    D=np.zeros((CH,CW),np.float32)
    for i,(te,den,out,AGE) in SMK.items():
        for T in (t,t+DUR):
            ag=T-te; ok=(ag>=0)&(ag<AGE-.05)
            if not ok.any(): continue
            ix=np.where(ok)[0]; f=ag[ix]*30; k=f.astype(int); w=(f-k)[:,None]; p=out[k,ix]*(1-w)+out[k+1,ix]*w; a=ag[ix]; X,Y=p[:,0]-CX0,p[:,1]-CY0; h=np.clip(a/AGE,0,1)
            wt=den[ix]*(1-sm(.45,.97,h))*.115; G=(X>1)&(X<CW-3)&(Y>1)&(Y<CH-3)
            for lo,hi,s in ((0,.5,1.0),(.5,1.3,1.5),(1.3,2.2,2.4),(2.2,9,3.8)):
                q=G&(a>=lo-.15)&(a<hi+.15); o=np.clip((a-lo+.15)/.3,0,1)*np.clip((hi+.15-a)/.3,0,1) if lo>0 else np.clip((hi+.15-a)/.3,0,1)
                if not q.any(): continue
                xi,yi=X[q].astype(int),Y[q].astype(int); fx,fy=X[q]-xi,Y[q]-yi; ww=(wt*o*sm(4,120,Y))[q]; B=np.zeros(CH*CW)
                for dx,dy,c in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)): B+=np.bincount((yi+dy)*CW+xi+dx,ww*c,CH*CW)
                D+=bl(B.reshape(CH,CW),s)
    return D
LUT=255*(np.arange(0,2561)/2560.)**.90
def paint(t):
    t=t%DUR; I=[]
    for i in range(3): L,hs,ws,th=flame(i,t); I.append(min(1.1,L)**.8*(1+.055*wob(t,1.3+2.1*i)*(.4 if i==1 and 7<t<9.8 else 1)+(.05*math.sin(36*tt_(t))*whisper(t) if i==1 else 0)))
    I[1]*=1+.16*pulse(t,5.8,7.6,9.6,11.)
    lt=AMB+sum(s*k for s,k in zip(SH,I)); im=WALL*lt; dk=np.clip(1-lt,0,1); im=im*(1-dk*np.array((.10,.02,-.10),np.float32))
    for i in range(3): wick(im,i,t)
    D=fog(t)
    if D.max()>.002:
        al=1-np.exp(-D); g=sum(k*110.**2/(q*q+150.**2) for k,q in zip(I,d))+.24; im=im*(1-.35*al[...,None])+(al*np.clip(g,0,1.1))[...,None]*np.array((205,176,142),np.float32)
    for i in range(3): draw(im,i,t)
    return im
def frame(t):
    f=cv2.resize(paint(t),(FW,FH),interpolation=cv2.INTER_AREA); o=PAGE.copy(); o[Y0:Y0+FH,X0:X0+FW]=(np.interp(np.clip(f,0,255),np.arange(0,2561)/2560.*255,LUT)+.5).clip(0,255).astype(np.uint8); return o
if __name__=="__main__":
    import time; s=time.time(); T=[float(x) for x in sys.argv[2:]]; V=[frame(x)[Y0:Y0+FH,X0:X0+FW] for x in T]; print("sec/frame",(time.time()-s)/len(T))
    if sys.argv[1]=="z": V=[cv2.resize(v[60:400,200:750],None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC) for v in V]
    Image.fromarray(np.vstack([np.hstack(V[i:i+2]) for i in range(0,len(V)//2*2,2)])).save("p.png")

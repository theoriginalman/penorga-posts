import sys; sys.path[:0]=["../toolkit"]
from base import *
OUT="Penorga_Deep_Heart"; PG=np.array((250,247,240),np.float32); P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); Y0,Y1=470,1190; PH,PW=Y1-Y0,1080; A=P[Y0:Y1].astype(np.float32); yy,xx=np.mgrid[Y0:Y1,0:PW].astype(np.float32); rng=np.random.default_rng(17); CX,GY=538.,905.
# ---- the painted loose leaves come off; live ones replace them
dk=(A.min(2)<222).astype(np.uint8); n,lb,st,_=cv2.connectedComponentsWithStats(dk); m=np.zeros((PH,PW),np.uint8)
for i in range(1,n):
    x,y,w_,h_,a=st[i]
    if a<170 and x>735 and 590<y+Y0<888 and w_<26 and h_<26 and (x>835 or y+Y0>855): m[lb==i]=255
m=cv2.dilate(m,np.ones((7,7),np.uint8)); A[m>0]=PG; Q=np.clip(A/PG,.02,1)
# ---- the tree above ground on one layer, ground, seedlings and roots on the other
top=np.maximum(1-sm(872,884,yy),(1-sm(903,907,yy))*sm(395,440,xx)*(1-sm(636,682,xx)))[...,None]; QT=Q**top; QB=Q**(1-top)
# ---- wind: one direction, calm then storm then calm
tt=np.linspace(0,DUR,1201); dt=DUR/1200
def wind(t): return .10+.90*float(sm(1.5,4.4,t))*(1-float(sm(6.9,9.4,t)))
gst=lambda t:1+.16*math.sin(TAU*5*t/DUR+1)+.10*math.sin(TAU*8*t/DUR); W=np.array([wind(t)*gst(t) for t in tt]); S=np.concatenate([[0],np.cumsum((W[1:]+W[:-1])/2*dt)]); L_=720; S*=4*L_/S[-1]; run_=lambda t:float(np.interp(t,tt,S)); Wt=lambda t:float(np.interp(t,tt,W))
q=v=0.; H_=[]; om=TAU/1.7
for lp in range(4):
    H_=[]
    for w in W[:-1]: v+=dt*(om*om*(w**1.4-q)-2*.42*om*v); q+=dt*v; H_.append(q)
H_=np.array(H_+[H_[0]]); lean=lambda t:float(np.interp(t,tt,H_))
def field(sx,sy,seed,ch=2):          # noise that repeats every L_ pixels sideways, so the gusts can travel for ever
    r=np.random.default_rng(seed); o=[]
    for _ in range(ch): z=r.normal(0,1,(PH,L_)).astype(np.float32); z=np.concatenate([z,z,z],1); z=cv2.GaussianBlur(z,(0,0),sigmaX=sx,sigmaY=sy)[:,L_:2*L_]; o.append(z/z.std())
    return o
G1=field(62,48,1); G2=field(9,8,2)
def adv(f,s): k=int(s)%L_; a=s-int(s); r=[np.concatenate([np.roll(z,k,1)]*2,1)[:,:PW] for z in f]; r2=[np.concatenate([np.roll(z,k+1,1)]*2,1)[:,:PW] for z in f]; return [x*(1-a)+y*a for x,y in zip(r,r2)]
hh=np.clip(GY-yy,0,None)/380.; rx=xx-CX; tip=np.clip(np.hypot(rx/370,(yy-760)/260),0,1.2)*sm(.06,.30,hh)*sm(40,150,np.abs(rx)+np.clip(800-yy,0,200)*.55)
def bend(t):
    l=lean(t); w=Wt(t); g=adv(G1,run_(t)); f=adv(G2,run_(t)*1.0); a=.115*l
    sx=56*l*hh**1.5; sy=a*rx*sm(.05,.55,hh)*np.where(rx>0,1.,.62)+10*l*hh**2      # leans over, the windward side lifts, the far side dips
    sx=sx+tip*(13*w*(1+.75*g[0])*np.where(rx>0,.8,1.)+(.7+2.1*w)*f[0]); sy=sy+tip*(8.5*w*g[1]+(.6+1.9*w)*f[1]+5*w*np.clip(rx/370,0,1))
    return sx,sy
# ---- the red in the roots
lum=A@np.array((.3,.59,.11),np.float32); ink=np.clip((236-lum)/95,0,1)**1.35*sm(905,926,yy); d0=np.hypot((xx-CX)/1.05,(yy-930)/.95)+cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),14)*160
RED=np.clip(np.stack([lum*1.02+34,lum*.60+2,lum*.54],2),0,255)
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
def roots(F,t):
    R=key(t,[(0,0),(3.0,0),(6.4,470),(8.6,470),(11.3,0),(12,0)]); al=key(t,[(0,0),(3.0,0),(4.2,1),(8.8,1),(11.2,0),(12,0)])
    if al<=0: return F
    k=(1-sm(R-70,R+10,d0))*ink*al*.92; pul=.5+.5*np.sin(d0/38-TAU*(t-3)/1.5); k=np.clip(k*(.80+.20*pul),0,1)[...,None]; return F*(1-k)+RED*k
# ---- leaves
cand=np.argwhere((A[...,1]>A[...,0]+3)&(lum<170)&(yy<860)); LV=[]; edge=cand[(cand[:,1]>600)|(rng.random(len(cand))<.25)]
wt=np.clip(W[:-1]-.12,0,None)**1.25*(tt[:-1]<8.3); wt/=wt.sum()
for i in range(230):
    t0=float(rng.choice(tt[:-1],p=wt)) if i>5 else rng.uniform(0,12); y,x=edge[rng.integers(len(edge))]; LV.append((t0,float(x),float(y+Y0),rng.uniform(.62,1.15),rng.uniform(10,34),rng.uniform(0,TAU),rng.uniform(4,9),rng.uniform(2.6,4.6),rng.integers(4),rng.uniform(0,TAU)))
COL=[(86,98,72),(104,110,78),(70,80,62),(122,104,70)]
Sx=np.concatenate([S,S[1:]+S[-1]]); Tx=np.concatenate([tt,tt[1:]+DUR]); Kx=np.concatenate([[0],np.cumsum(np.clip(.55-np.concatenate([W[:-1],W[:-1]]),0,1)*dt)]); K2=lambda t:float(np.interp(t,Tx,Kx)); S2=lambda t:float(np.interp(t,Tx,Sx))
def leaves(F,t):
    for t0,x0,y0,k,fall,ph,spn,sz,c,ro in LV:
        u=(t-t0)%DUR
        if u>7: continue
        go=(S2(t0+u)-S2(t0))*k*.92*min(1,.35+u); x=x0+go+14*lean(t0); 
        if x>1090: continue
        y=y0+fall*u+150*(K2(t0+u)-K2(t0))+7*math.sin(ph+go/52)-7*math.sin(ph)+4*math.sin(2.3*ph+go/23)-4*math.sin(2.3*ph); land=904.-sz*.3; a=min(1,u*4)
        if y>land: a*=max(0,1-(y-land)/26); y=land
        y=max(y,500.)
        if a<=.02 or u>6: a*=max(0,7-u)
        an=ro+go/60+spn*.25*math.sin(u*2); w_=sz*(.22+.55*abs(math.cos(ph+spn*u*.8))); s=np.linspace(-1,1,7); X=s*sz*1.55; e=(1-s*s)*w_; pts=np.concatenate([np.stack([X,e+.9*s*s],1),np.stack([X,-e+.9*s*s],1)[::-1]]); ca,sa=math.cos(an),math.sin(an); pts=pts@np.array([[ca,sa],[-sa,ca]])+(x,y-Y0); bx,by=int(x)-10,int(y-Y0)-10
        if bx<0 or by<0 or bx+20>PW or by+20>PH: 
            if bx+20>PW: 
                m=np.zeros((20,20),np.uint8); cv2.fillPoly(m,[np.round((pts-(bx,by))*16).astype(np.int32)],255,cv2.LINE_AA,4); wd=PW-bx
                if wd>0 and by>0: k_=(m[:,:wd]/255.*a*.9)[...,None]; F[by:by+20,bx:PW]=F[by:by+20,bx:PW]*(1-k_)+np.array(COL[c],np.float32)*k_
            continue
        m=np.zeros((20,20),np.uint8); cv2.fillPoly(m,[np.round((pts-(bx,by))*16).astype(np.int32)],255,cv2.LINE_AA,4); k_=(m/255.*a*.9)[...,None]; F[by:by+20,bx:bx+20]=F[by:by+20,bx:bx+20]*(1-k_)+np.array(COL[c],np.float32)*k_
    return F
# ---- a few hairlines of wind
ST=[(rng.uniform(0,1),rng.uniform(535,868),rng.uniform(90,210),rng.uniform(0,TAU),rng.uniform(.5,1)) for _ in range(16)]
def streaks(t):
    w=max(0,(Wt(t)-.3)/.7); im=np.zeros((PH,PW),np.uint8)
    if w<=0: return None
    for o,y,ln,ph,a in ST:
        h=((run_(t)/(2*L_)+o)%1)*1440-120; X=np.linspace(h-ln,h,22); Y=y+5*np.sin(X/80+ph); al=np.sin(np.linspace(0,math.pi,22))*a*w
        pt=np.round(np.stack([X,Y-Y0],1)*16).astype(np.int32)
        for j in range(21): cv2.line(im,tuple(map(int,pt[j])),tuple(map(int,pt[j+1])),int(255*max(0,al[j])),1,cv2.LINE_AA,4)
    return im
def frame(t):
    t=t%DUR; sx,sy=bend(t); T=cv2.remap(QT.astype(np.float32),(xx-sx).astype(np.float32),(yy-sy-Y0).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(1,1,1))
    # the seedlings only nod
    sd=(sm(225,240,xx)*sm(870,884,xx)+(1-sm(232,250,xx)))*np.clip(903-yy,0,30)/30; B=cv2.remap(QB.astype(np.float32),(xx-sd*(2.6*Wt(t)+.7*Wt(t)*np.sin(TAU*9*t/DUR+xx/20))).astype(np.float32),yy-Y0,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    F=PG*np.ones((PH,PW,1),np.float32); s=streaks(t)
    if s is not None: k=(s/255.*.34).astype(np.float32)[...,None]; F=F*(1-k)+np.array((120,118,110),np.float32)*k
    F=F*T*B; F=roots(F,t); F=leaves(F,t); O=P.copy(); O[Y0:Y1]=np.clip(F+.5,0,255).astype(np.uint8); return O
if __name__=="__main__":
    if sys.argv[1]=="p":
        print("lean",[round(lean(x),2) for x in range(12)]); check(frame,[0,5,7]); T=[0,2.6,3.6,4.6,5.6,6.8,8.4,9.6,11.2]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[490:1180],(660,422),interpolation=cv2.INTER_AREA) for x in T[i:i+3]]) for i in range(0,9,3)])).save("z.png")
        Image.fromarray(frame(5.9)[490:1180]).save("e.png")
    else: run(frame,"tree.wav",OUT+".mp4")

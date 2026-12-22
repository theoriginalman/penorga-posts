import sys
exec(open("wc_sol_still.py").read().split('if __name__')[0])
base=np.clip(STILL,0,255).astype(np.float32)
LEAF=np.load("/home/claude/wc/sol_leaf.npy"); BIRD=np.load("/home/claude/wc/sol_bird.npy"); BMSK=np.load("/home/claude/wc/sol_birdm.npy")
GX0,GY0=378.0,1250.0                         # where the stem meets the ground
KL=0.545; LFL=651*KL; STM=262.0; LTOT=STM+LFL
A0,A1,B0,B1=180,900,600,1308                 # working window
yy0,xx0=np.mgrid[0:H,0:W].astype(np.float32)
shd=np.exp(-(((xx0-GX0-3)/34)**2+((yy0-GY0-1)/7.0)**2))[...,None]
base=base*(1-shd*np.array((0.20,0.22,0.25),np.float32))
def cover(t):  return float(sm(1.5,4.3,t)*(1-sm(9.0,11.3,t)))
def pose(t):
    c=cover(t); p=TAU*t/DUR
    w=0.035*math.exp(-max(0,t-4.1)/0.9)*math.sin(TAU*(t-4.1)/1.15)*float(sm(3.9,4.3,t))*(1-sm(8.4,9.0,t))
    th0=math.radians(-13+9*c)+0.008*math.sin(2*p); tot=math.radians(34+100*c)+w+0.02*math.sin(2*p+1)+0.012*math.sin(5*p)
    v=np.linspace(0,1,181); th=th0+tot*sm(0.12,1.02,v)**1.0
    ds=LTOT/180; x=GX0+np.r_[0,np.cumsum(np.sin((th[1:]+th[:-1])/2))*ds]; y=GY0-np.r_[0,np.cumsum(np.cos((th[1:]+th[:-1])/2))*ds]
    return v*LTOT,th,x,y,c
q=4; ex,ey=np.meshgrid(np.arange(A0,A1+q,q,dtype=np.float32),np.arange(B0,B1+q,q,dtype=np.float32))
def leaf(t):
    s,th,x,y,c=pose(t)
    D=(ex[...,None]-x[::3])**2+(ey[...,None]-y[::3])**2; i=D.argmin(-1)*3
    tx,ty=np.sin(th)[i],-np.cos(th)[i]; rx,ry=ex-x[i],ey-y[i]
    al=rx*tx+ry*ty; S_=s[i]+al; N=-rx*ty+ry*tx           # along the spine, and to its right
    sy_=np.where(S_<STM,1255-S_*(1255-675)/STM,675-(S_-STM)/KL)
    kn=np.where(S_<STM,1/0.62,1/KL)
    mx=212+N*kn-60; my=sy_
    f=lambda a:cv2.resize(a.astype(np.float32),None,fx=q,fy=q,interpolation=cv2.INTER_LINEAR)
    H_,W_=B1-B0,A1-A0
    M=np.array([[1,0,-(q-1)/2],[0,1,-(q-1)/2]],np.float32)
    up=lambda a:cv2.warpAffine(a.astype(np.float32),np.array([[q,0,0],[0,q,0]],np.float32),(W_,H_),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    out=cv2.remap(LEAF,up(mx),up(my),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    n=up(N); lit=1.03-0.16*np.clip(n/70,-1,1)*sm(STM,STM+60,up(S_))*c
    return out[...,:3]*lit[...,None],out[...,3]/255,(x[-1],y[-1],c)
KB=0.60; BX,BY=0,1246.0
_,_,xs,ys,_=pose(6.0); BX=float(xs[int(180*0.80)])-30     # bird sits under the middle of the leaf
FX,FY=742-590,1166-840; EX,EY=685-590,914-840
_b8=(np.clip(BIRD,0,1)*255).astype(np.uint8); _m=np.zeros(_b8.shape[:2],np.uint8); cv2.circle(_m,(int(EX),int(EY)),18,255,-1)
LID=cv2.inpaint(_b8,_m,9,cv2.INPAINT_TELEA).astype(np.float32)/255
_gr=BIRD[EY+22:EY+62,EX-20:EX+20]; _gr=_gr-cv2.GaussianBlur(_gr,(0,0),5); LID[EY-20:EY+20,EX-20:EX+20]+=_gr*0.8*(_m[EY-20:EY+20,EX-20:EX+20,None]>0)
by_,bx_=np.mgrid[0:260,0:280].astype(np.float32); OX,OY=int(BX-140),int(BY-235)
def bird(F,t,c):
    sp=BIRD.copy()
    e=float(sm(5.0,5.8,t)*(1-sm(9.3,9.7,t)))+float(sm(0.80,0.90,t)*(1-sm(0.96,1.08,t)))
    if e>0:
        yy,xx=np.mgrid[0:375,0:375].astype(np.float32); rr=np.sqrt((xx-EX)**2+(yy-EY)**2)
        disc=1-sm(15.0,18.5,rr); lid=disc*(1-sm(-1.5,1.5,yy-(EY-16+32*e)))
        col=LID*(1-0.10*np.exp(-((yy-EY-6)/6)**2))[...,None]
        sp=sp*(1-lid[...,None])+col*lid[...,None]
        if e>0.6:
            ln=np.exp(-((yy-(EY+6-0.040*(xx-EX)**2))/2.0)**2)*(np.abs(xx-EX)<13)*sm(0.6,1,e)*0.95
            sp=sp*(1-ln[...,None])+np.array((0.17,0.11,0.08),np.float32)*ln[...,None]
    p=TAU*t/DUR
    up=np.clip((BY-by_-OY)/190,0,1)                       # 0 at the feet, 1 at the head
    cold=(1-c); sh=cold*1.3*math.sin(TAU*7*t)*(0.55+0.45*math.sin(3*p))
    kx=KB*(1+(0.075*c+0.012*math.sin(4*p)*c)*np.sin(np.pi*np.clip(up*1.05,0,1))); ky=KB*(0.965+0.065*c+0.010*math.sin(4*p)*c)
    dx=sh*up-5*c*up*up
    mx=(bx_+OX-BX-dx)/kx+FX; my=(by_+OY-BY)/ky+FY
    r=cv2.remap(sp,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_AREA if False else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(1,1,1))
    ms=cv2.remap(BMSK,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR)
    r=1-(1-r)*(1+0.05*c)
    F[OY:OY+260,OX:OX+280]*=np.clip(r,0,1.05); return ms
rng=np.random.default_rng(15)
R0,R1,RT=140,940,618
XS=np.linspace(R0+10,R1-10,72)+rng.uniform(-5,5,72); rng.shuffle(XS)
RAIN=[(x,rng.uniform(0,1),int(rng.integers(9,13)),rng.uniform(1232,1276),rng.uniform(0.6,1),rng.uniform(22,34)) for x in XS]
FALL=0.62
def frame(t):
    t=t%DUR; F=base.copy()
    lc,la,(tx,ty,c)=leaf(t)
    bm=bird(F,t,c)
    # leaf in front of everything, with a light shade on the bird beneath it
    a=la[...,None]; F[B0:B1,A0:A1]=F[B0:B1,A0:A1]*(1-a)+lc*a
    # what the rain lands on in each column
    surf=np.full(W,9999.0); 
    hit=la>0.5; col=hit.any(0); surf[A0:A1][col]=hit.argmax(0)[col]+B0
    bh=bm>0.5; cb=bh.any(0); sb=bh.argmax(0)+OY; o=surf[OX:OX+280]; o[cb]=np.minimum(o[cb],sb[cb]+3)
    K=4; h_=B1-B0; X0,X1=R0-20,R1+20
    im=np.zeros((h_*K,(X1-X0)*K),np.uint8); P=lambda x,y:(int(round((x-X0)*K)),int(round((y-B0)*K)))
    def splash(x,y,v,g):
        al=int(215*(1-v**2)*g)
        for sg,ln,hh in ((-1,13,44),(0.8,15,52),(0.15,10,70),(-0.45,12,30)):
            cv2.circle(im,P(x+sg*ln*(0.15+v),y-hh*v*(1-v)-1.5),int(6.5*(1-0.5*v)),al,-1,cv2.LINE_AA)
    for x,ph,n,gy,g,ln in RAIN:
        T=DUR/n; tau=((t/T+ph)%1.0)*T; s_=surf[int(x)]; end=min(s_,gy)
        v0=(1276-RT)/FALL; y=RT+v0*tau
        if y<end+ln:
            y1=min(y,end); y0=y-ln
            if y0<end and y1>RT:
                al=int(190*g*sm(RT,RT+90,y1)); cv2.line(im,P(x,max(y0,RT)),P(x,y1),al,9,cv2.LINE_AA)
        v=(tau-(end-RT)/v0)/0.30
        if 0<=v<1: splash(x,end,v,g)
    # water gathering on the tip of the leaf and dripping off
    for k in range(9):
        t0=3.9+0.66*k; u=t-t0
        if 0<=u<1.0 and t0<9.2:
            gr=sm(0,0.38,u); f=max(0,u-0.38); y=ty+4+700*f*f*1.0+90*f
            if y<1260: cv2.ellipse(im,P(tx,y),(int(11*gr),int((13+10*min(1,f*6))*gr)),0,0,360,210,-1,cv2.LINE_AA)
            tf=(-90+math.sqrt(90**2+4*700*(1260-ty-4)))/(1400); v=(f-tf)/0.26
            if 0<=v<1: splash(tx,1260,v,1.1 if False else 1.0)
    im=cv2.resize(im,(X1-X0,h_),interpolation=cv2.INTER_AREA).astype(np.float32)[...,None]/255
    F[B0:B1,X0:X1]=F[B0:B1,X0:X1]*(1-im)+np.array((92,118,150),np.float32)*im
    return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    m=sys.argv[1]
    if m=="loopcheck": print(float(np.abs(frame(0).astype(np.float32)-frame(DUR)).mean()),"bird x",BX,"tip rest",pose(0)[2][-1],pose(0)[3].min(),"cover tip",xs[-1],ys[-1],"apex",ys.min(),file=sys.stderr)
    elif m=="preview":
        import time; z=time.time(); Image.fromarray(np.hstack([frame(0.3),frame(6.5)])).save("/home/claude/wc/sol_prev.png"); print("s/frame",(time.time()-z)/2)
        Image.fromarray(np.hstack([frame(2.8)[600:1300,180:960],frame(9.9)[600:1300,180:960]])).save("/home/claude/wc/sol_mid.png")
        z=frame(6.5); x=int(BX); Image.fromarray(np.hstack([frame(0.4)[1050:1290,x-130:x+130],z[1050:1290,x-130:x+130]])).resize((1560,720),Image.LANCZOS).save("/home/claude/wc/sol_b.png")
    elif m=="render":
        for i in range(int(DUR*FPS)): sys.stdout.buffer.write(frame(i/FPS).tobytes())

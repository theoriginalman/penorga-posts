import sys
exec(open("wc_dis_still.py").read().split('if __name__')[0])
base=np.clip(STILL,0,255).astype(np.float32)
C=[np.load(f"/home/claude/wc/dis_cup{k}.npy") for k in (0,1)]
k=0.9; TOP=794; yy=lambda y:TOP+(y-850)*k
LX0=75; RX0=1008-100                       # left edge of left saucer; right edge of right saucer when close
lx=lambda x:LX0+(x-62)*k
rx=lambda x:RX0-(962-x)*k
HY=yy(937); KL=lx(436); KR=rx(591)
SL=100.0; LEN=(KR+SL-KL)*1.0015
YA,YB=760,1180
def bump(t,t0,a,b): x=t-t0; return sm(0,a,x)*np.exp(-np.maximum(x-a,0)/b)*(1-sm(1.6,2.2,x))
def state(t):
    u=sm(0.5,3.3,t)*(1-sm(6.5,9.3,t))
    tug=bump(t,3.15,0.28,0.45)+0.85*bump(t,4.75,0.28,0.5)
    ten=sm(2.9,3.4,t)*(1-sm(6.4,6.8,t))
    return float(u),float(tug),float(ten)
def cup(F,pg,ox,oy):
    M=np.array([[k,0,ox],[0,k,oy-YA]],np.float32)
    q=cv2.warpAffine(pg,M,(W,YB-YA),flags=cv2.INTER_AREA if False else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(1,1,1))
    F[YA:YB]*=q
rng=np.random.default_rng(6)
HAIR=[(i%2,rng.uniform(-0.9,0.9),rng.uniform(9,21),rng.uniform(-0.5,0.5),rng.uniform(0,TAU)) for i in range(12)]
tex=cv2.GaussianBlur(rng.normal(size=(YB-YA,W)).astype(np.float32),(0,0),2.0); tex=1+0.55*tex/np.abs(tex).max()
def curve(A,B,t,ten,n=160):
    d=B[0]-A[0]; s=np.linspace(0,1,n)
    sag=math.sqrt(max(0,3/8*d*d*(LEN/d-1)))
    w=(1-ten)*7.0*math.sin(TAU*(t-9.3)/1.5+0.4)*math.exp(-max(0,(t-9.3))/1.3)*float(t>9.0)*sm(9.0,9.6,t)*(1-sm(11.2,11.9,t))
    vib=ten*(1.1+2.4*(bump(t,3.2,0.12,0.5)+bump(t,4.8,0.12,0.5)))*math.sin(TAU*7*t)
    x=A[0]+d*s+w*np.sin(math.pi*s); y=A[1]+(B[1]-A[1])*s+4*sag*s*(1-s)+vib*np.sin(math.pi*s)
    return np.stack([x,y],1)
def thread(F,A,B,t,ten,tug):
    K=4; X0,X1=int(A[0]-60),int(B[0]+60); h,w=YB-YA,X1-X0
    ms=np.zeros((h*K,w*K),np.uint8); dk=ms.copy()
    P=lambda p:tuple(np.round((np.asarray(p)-(X0,YA))*K).astype(int).tolist())
    c=curve(A,B,t,ten); seg=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; L=seg[-1]
    at=lambda s:np.array([np.interp(s,seg,c[:,0]),np.interp(s,seg,c[:,1])])
    half=17+8*ten+5*tug; m=L*0.5; a,b=m-half,m+half
    def poly(img,s0,s1,wd,val=255):
        pts=np.array([P(at(s)) for s in np.linspace(s0,s1,60)],np.int32); cv2.polylines(img,[pts],False,val,wd,cv2.LINE_AA)
    poly(ms,0,a,19); poly(ms,b,L,19); poly(ms,a,b,6)          # thread, and the one strand still holding
    for s in np.arange(5,L,6.2):                                # twist of the yarn
        if a-2<s<b+2: continue
        q=at(s); g=at(s+1)-at(s-1); g=g/np.hypot(*g); nn=np.array([-g[1],g[0]])
        cv2.line(dk,P(q-nn*2.1-g*1.9),P(q+nn*2.1+g*1.9),150,5,cv2.LINE_AA)
    for side,an,ln,cu,ph in HAIR:                               # frayed ends
        s=a if side==0 else b; q=at(s); g=at(s+1)-at(s-1); g=g/np.hypot(*g)*(1 if side==0 else -1)
        th=math.atan2(g[1],g[0])+an*(1-0.25*ten)+0.10*ten*math.sin(TAU*6*t+ph)+0.05*math.sin(TAU*2*t/DUR+ph)
        pts=[P(q-g*3)]
        for j in range(1,7):
            v=j/6; aa=th+cu*v; pts.append(P(q+ln*v*np.array([math.cos(aa),math.sin(aa)])+np.array([0,4.0*v*v])))
        cv2.polylines(ms,[np.array(pts,np.int32)],False,255,5,cv2.LINE_AA)
    for (px,py),sg in ((A,-1),(B,1)):                           # wrapped round each handle, with a knot and tails
        hx=px+sg*10.5
        for j in (-4.6,0,4.6):
            cv2.line(ms,P((hx-11.5,py+j-1.2)),P((hx+11.5,py+j+1.2)),255,17,cv2.LINE_AA)
        for j in (-2.3,2.3): cv2.line(dk,P((hx-11,py+j-1.2)),P((hx+11,py+j+1.2)),130,4,cv2.LINE_AA)
        cv2.circle(ms,P((px,py)),18,255,-1,cv2.LINE_AA); cv2.circle(dk,P((px+sg*0.5,py+0.5)),10,90,3,cv2.LINE_AA)
        for e,(dx,dy) in enumerate(((-sg*5,20),(sg*2,24))):
            pts=np.array([P((px+dx*v+2.5*math.sin(3*v+e),py+3+dy*v)) for v in np.linspace(0,1,10)],np.int32); cv2.polylines(ms,[pts],False,255,9,cv2.LINE_AA)
    ms=cv2.resize(ms,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255; dk=cv2.resize(dk,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    al=(0.93*ms)[...,None]; col=np.array((178,40,42),np.float32)*tex[:h,X0:X1,None]
    col=col*(1-0.5*dk[...,None])
    F[YA:YB,X0:X1]=F[YA:YB,X0:X1]*(1-al)+col*al
def frame(t):
    t=t%DUR; u,tug,ten=state(t)
    dl=6.0*tug; dr=SL*u+8.0*tug
    F=base.copy()
    cup(F,C[0],LX0+dl-(62-20)*k,yy(800)); cup(F,C[1],RX0+dr-(962-530)*k,yy(800))
    thread(F,(KL+dl,HY),(KR+dr,HY),t,ten,tug)
    return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    m=sys.argv[1]
    if m=="loopcheck": print(float(np.abs(frame(0).astype(np.float32)-frame(DUR)).mean()),"seam",float(np.abs(frame(0).astype(np.float32)-frame(DUR-1/30)).mean()),file=sys.stderr)
    elif m=="preview":
        Image.fromarray(np.hstack([frame(0.2),frame(3.45)])).save("/home/claude/wc/dis_prev.png")
        Image.fromarray(np.vstack([frame(x)[800:1080,330:780] for x in (0.2,2.2,3.45)])).resize((900,1680),Image.LANCZOS).save("/home/claude/wc/dis_z.png")
    elif m=="render":
        for i in range(int(DUR*FPS)): sys.stdout.buffer.write(frame(i/FPS).tobytes())

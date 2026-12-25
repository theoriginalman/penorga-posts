import sys; sys.path[:0]=["../toolkit"]
from base import *
import book_page
OUT="Penorga_I_Wasted_Time"; WD=1100; CYP=807
book_page.free("sand_raw.png",["I wasted time,","and now doth time waste me."],"William Shakespeare",OUT+".png",width=WD,cy=CYP,y=232)
PG=np.array((250,247,240),np.float32); P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); Y0,Y1=410,1190; PH,PW=Y1-Y0,1080; A=P[Y0:Y1].astype(np.float32); yy,xx=np.mgrid[Y0:Y1,0:PW].astype(np.float32); rng=np.random.default_rng(31)
S=WD/1536.; X_O=540-WD//2; Y_O=CYP-round(WD*1024/1536)//2; rx=(xx-X_O)/S; ry=(yy-Y_O)/S; px=lambda x:x*S+X_O; py=lambda y:y*S+Y_O
paint=np.clip((np.abs(A-PG).max(2)-5)/16,0,1); MAN=(ry<840)&(rx>335)&(rx<1200)&(paint>0)&(ry<905-.42*np.clip(440-rx,0,200)+0*rx); man=MAN.astype(np.float32); BED=PG+(A-PG)*(1-man)[...,None]
def nf(s,k):
    z=cv2.GaussianBlur(np.random.default_rng(k).normal(0,1,(PH,PW)).astype(np.float32),(0,0),s); return z/z.std()
n1,n2,n3=nf(20,1),nf(6,2),nf(.8,3); white=np.random.default_rng(4).random((PH,PW)).astype(np.float32)
arm=(rx>868)&(ry<478)&(ry>335)
# ---- when each grain lets go: the hand first, then the arm, then everything from the top down
TB=3.75+np.clip(ry-125,0,800)/715*2.75-.35*np.exp(-((rx-880)/120)**2)*(ry<520)
T=np.where(arm,2.45+(1185-rx)/310*1.95,TB)+.20*n1+.09*n2+.05*n3+(white**5)*.35
# ---- when it comes back: from the ground up, the hand last
B=np.where(arm,9.80+(rx-868)/315*1.55,8.25+np.clip(845-ry,0,800)/720*2.55)+.10*n1+.05*n2+.03*n3+(white**5)*.12
# ---- the heap
cum=lambda F,d:(np.sort(F[MAN])+d)
Ts,Bs=cum(T,.36),cum(B,0.); heap=lambda t:float(np.searchsorted(Ts,t)/len(Ts)*(1-np.searchsorted(Bs,t)/len(Bs)))
colx=(np.arange(PW)-X_O)/S; q=np.abs(colx-770)/545; prof=np.clip(1-q,0,1)**1.15; prof=cv2.GaussianBlur(prof[None].astype(np.float32),(0,0),17)[0]; lump=cv2.GaussianBlur(rng.normal(0,1,PW).astype(np.float32)[None],(0,0),26)[0]; lump/=lump.std(); jag=cv2.GaussianBlur(rng.normal(0,1,PW).astype(np.float32)[None],(0,0),.8)[0]
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
cone=np.clip(1-np.abs(colx-1152)/62,0,1); cone=cv2.GaussianBlur(cone[None].astype(np.float32),(0,0),6)[0]
def small(t): return key(t,[(0,.22),(3.2,1.),(4.0,1.),(6.0,.6),(8.4,.5),(10.6,0),(11.75,0),(12,.22)]) if t<11.75 else .22*(t-11.75)/.25
def top(t):
    m=heap(t); return 852-(m**.8*(178*prof+7*lump*prof)+small(t)*21*cone)+jag*1.1*np.clip((m**.8*178*prof+small(t)*21*cone)/8,0,1),m
patch=A[int(py(560))-Y0:int(py(760))-Y0,int(px(600)):int(px(800))]; pt=patch/cv2.GaussianBlur(patch,(0,0),7); h_,w_=pt.shape[:2]; tl=np.concatenate([np.concatenate([pt,pt[:,::-1]],1),np.concatenate([pt[::-1],pt[::-1,::-1]],1)],0); fl_=np.clip(pt.reshape(-1,3),.55,1.45); TEX=cv2.GaussianBlur(fl_[np.random.default_rng(6).integers(0,len(fl_),(PH,PW))].astype(np.float32),(0,0),.55); TEX=1+(TEX-1)*1.5
def mound(F,t):
    y,m=top(t); h=852-y; sl=np.gradient(cv2.GaussianBlur(h[None].astype(np.float32),(0,0),9)[0]); lit=np.clip(1.0+.30*sl,.84,1.10); a=np.clip((ry-y[None])*S+.5,0,1)*(1-sm(858,872,ry))*np.clip(h/5,0,1)[None]; dep=np.clip((ry-y[None])/120,0,1)
    col=np.array((219,163,97),np.float32)*(lit[None]*(1.02-.10*dep)*(1+.03*n1))[...,None]*(1+(TEX-1)); return F*(1-a[...,None])+col*a[...,None],y
# ---- falling grains
ys,xs=np.nonzero(MAN&(paint>.6)); pick=rng.random(len(ys))<.40; ys,xs=ys[pick],xs[pick]; gT=T[ys,xs]; gB=B[ys,xs]; gC=np.clip(A[ys,xs]*rng.uniform(.80,1.08,(len(ys),1)),0,255).astype(np.float32); N=len(ys); bad=gC.min(1)>150; gC[bad]=gC[~bad][rng.integers(0,(~bad).sum(),bad.sum())]; vx=rng.normal(0,13,N)+np.where(arm[ys,xs],0,(xs-px(770))*.10); lag=rng.uniform(0,.10,N); GR=1500.
pk2=rng.random(N)<.42; dur=rng.uniform(.42,.60,N); xsrc=px(765)+(xs-px(765))*.42+rng.normal(0,16,N); ysrc=rng.uniform(424,452,N)
M=4200; sT=(rng.random(M)*3.05-.42)%DUR; sx=px(1150)+rng.normal(0,3.0,M); sv=rng.normal(0,5.5,M); sC=gC[rng.integers(0,N,M)]
def put(F,x,y,c,a):
    xi=np.round(x).astype(int); yi=np.round(y).astype(int)-Y0; ok=(xi>=0)&(xi<PW)&(yi>=0)&(yi<PH); xi,yi,c=xi[ok],yi[ok],c[ok]; a=np.broadcast_to(a,ok.shape)[ok][:,None]; F[yi,xi]=F[yi,xi]*(1-a)+c*a
def fall(F,x,y,v,c,a,yl):
    ok=y<yl; x,y,v,c=x[ok],y[ok],v[ok],c[ok]; a=np.broadcast_to(a,ok.shape)[ok]
    for k in (.0,.33,.66): put(F,x,y-v/FPS*k*.7,c,a*(1-.45*k))
def frame(t):
    t=t%DUR; al=np.where(t<7.6,np.clip((T-t)/.03,0,1),np.clip((t-B)/.03,0,1))*man; F=BED*(1-al[...,None])+A*al[...,None]; F,yt=mound(F,t); land=yt*S+Y_O
    u=t-gT-lag; i=(u>0)&(u<1.1); u=u[i]; x=xs[i]+vx[i]*u; y=ys[i]+Y0+.5*GR*u*u; fall(F,x,y,GR*u,gC[i],.92,land[np.clip(x.astype(int),0,PW-1)])
    r=1-(gB-t)/dur; i=pk2&(r>0)&(r<1); r=r[i]; x=xsrc[i]+(xs[i]-xsrc[i])*r**1.4; y=ysrc[i]+(ys[i]+Y0-ysrc[i])*r**1.8; fall(F,x,y,(ys[i]+Y0-ysrc[i])*1.8*r**.8/dur[i],gC[i],np.clip(r*4,0,1)*.9,np.full(len(x),2000.))
    u=(t-sT)%DUR; i=u<.9; u=u[i]; x=sx[i]+sv[i]*u; y=py(446)+30*u+.5*GR*u*u; fall(F,x,y,30+GR*u,sC[i],.95,land[np.clip(x.astype(int),0,PW-1)])
    O=P.copy(); O[Y0:Y1]=np.clip(F+.5,0,255).astype(np.uint8); return O
if __name__=="__main__":
    if sys.argv[1]=="p":
        print("grains",N,"hand",T[arm&MAN].min().round(2),"body",T[MAN].max().round(2),"build",B[MAN].min().round(2),B[MAN].max().round(2)); check(frame,[0,4.4,7.7]); Tm=[0,2.9,3.6,4.4,5.2,6.2,7.8,9.4,10.6]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[420:1130],(660,434),interpolation=cv2.INTER_AREA) for x in Tm[i:i+3]]) for i in range(0,9,3)])).save("z.png")
        Image.fromarray(np.hstack([frame(x)[500:1120,240:920] for x in (1.5,4.6)])).save("e.png")
    else: run(frame,"sand.wav",OUT+".mp4")

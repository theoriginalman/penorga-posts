"""A real storm sea seen from a window: Gerstner waves whose periods all divide 12 s, so the loop closes by itself.
Units are metres. The eye is HE metres above the water, FOC is the focal length in painting pixels."""
import math, numpy as np, numba as nb, cv2
DUR=12.; TAU=2*math.pi; G=9.81; HE=7.2; FOC=1100.
# travel direction in degrees: 0 = to the right, 90 = straight at the viewer. All of them run with the wind, from left to right.
def waves():
    r=np.random.default_rng(12); L=[]
    for n,a,ds in [(2,2.15,(38,)),(3,.95,(8,62)),(4,.42,(25,-12,70)),(5,.25,(45,5,80)),(6,.165,(20,58,-20)),(7,.115,(35,0,75)),(8,.085,(15,50,85)),(10,.055,(30,-15,65)),(12,.036,(5,45,75)),(14,.026,(25,60,-10)),(17,.017,(10,40,80)),(20,.012,(30,55,0))]:
        w=TAU*n/DUR; k=w*w/G
        for j,d in enumerate(ds):
            d=math.radians(d+r.uniform(-5,5)); L.append((k*math.cos(d),-k*math.sin(d),w,a/len(ds)**.5,r.uniform(0,TAU),k))
    L=np.array(L)
    # bring the big ones together at the ship in the middle of the storm: a crest there at t=TC
    for i in range(6): L[i,4]=(L[i,2]*TC-L[i,0]*XS-L[i,1]*ZS+(0,.5,-.4,.6,-.3,.2)[i])
    return L
TC=6.15; ZS=160.; XS=None
def setup(xs):
    global XS,WV; XS=xs; WV=waves(); return WV
@nb.njit(fastmath=True,cache=True)
def disp(X,Z,t,W,A,m):
    x=y=z=0.
    for i in range(m):
        kx,kz,w,a,p,k=W[i]; th=kx*X+kz*Z-w*t+p; s=math.sin(th); c=math.cos(th); a*=A; y+=a*c; q=.78*a/k; x-=q*kx*s; z-=q*kz*s
    return x,y,z
@nb.njit(parallel=True,fastmath=True,cache=True)
def grid(PX,ZR,t,W,A,cx,hz,rs,det,foamt,out,SK,E,SXW,SFO):
    H=ZR.size; N=PX.size; M=W.shape[0]; dh,dw=det.shape; fh,fw=foamt.shape
    for j in nb.prange(H):
        Z0=ZR[j]
        wt=np.empty(M); cut=M      # waves too small to see at this distance fade out
        for i in range(M):
            wt[i]=1. if i<2 else min(1.,max(0.,(TAU/W[i,5]*FOC*rs*HE/(Z0*Z0)-1.)/2.5))
        while cut>4 and wt[cut-1]<=0: cut-=1
        far=min(1.,max(0.,(Z0-90)/170.))
        for i in range(N):
            X=(PX[i]-cx)/FOC*Z0; x=X; y=0.; z=Z0; jxx=1.; jzz=1.; jxz=0.; dyx=0.; dyz=0.
            for m in range(cut):
                kx,kz,w,a,p,k=W[m]; a=a*A*wt[m]; th=kx*X+kz*Z0-w*t+p; s=math.sin(th); c=math.cos(th)
                q=.78/k*a; x-=q*kx*s; z-=q*kz*s; y+=a*c; jxx-=q*kx*kx*c; jzz-=q*kz*kz*c; jxz-=q*kx*kz*c; dyx-=a*kx*s; dyz-=a*kz*s
            # foam: where the surface is squeezed now, and where it was a moment ago
            J=jxx*jzz-jxz*jxz; fo=max(0.,(.60-J)/.40)*1.
            for h in range(1,6):
                tt=t-.32*h; b1=1.; b2=1.; b3=0.
                for m in range(min(15,cut)):
                    kx,kz,w,a,p,k=W[m]; c=math.cos(kx*X+kz*Z0-w*tt+p)*.78/k*a*A*wt[m]; b1-=kx*kx*c; b2-=kz*kz*c; b3-=kx*kz*c
                fo=max(fo,max(0.,(.60-(b1*b2-b3*b3))/.40)*(1-.15*h))
            # white water along the hull and trailing off downwind
            if abs(z-ZS)<9 and SFO>0:
                ex=(x-SXW)/14.; ez=(z-ZS+1.)/3.2; fo=max(fo,SFO*math.exp(-ex**4-ez*ez)*.95)
            # painted brushwork carried by the water
            u=(X*30+4000)%dw; v=(Z0*17+1000)%dh; d1=det[int(v),int(u)]; fd=min(1.,70./Z0); 
            u2=(X*46+900)%fw; v2=(Z0*24+300)%fh; lace=foamt[int(v2),int(u2)]
            dd=d1*fd
            nx=-(dyx*jzz-dyz*jxz)-dd*.16; nz=-(dyz*jxx-dyx*jxz)+dd*.10; ny=max(.15,J); l=1/math.sqrt(nx*nx+ny*ny+nz*nz); nx*=l; ny*=l; nz*=l
            vx=-x; vy=HE-y; vz=-z; l=1/math.sqrt(vx*vx+vy*vy+vz*vz); vx*=l; vy*=l; vz*=l
            nv=max(0.,nx*vx+ny*vy+nz*vz); F=.03+.80*(1-nv)**4.2; ry=2*nv*ny-vy; rx=2*nv*nx-vx; g=min(1.,max(0.,ry))
            g=g**.55
            # what the water mirrors: a paler low sky, dark cloud overhead, a bit lighter to the right where the wind has torn it
            s0=SK[0,0]*(1-g)+SK[1,0]*g; s1=SK[0,1]*(1-g)+SK[1,1]*g; s2=SK[0,2]*(1-g)+SK[1,2]*g; side=1+.35*rx
            hh=min(1.,max(0.,(y/ (3.2*A+.01)+.6)/1.6)); thin=hh*hh*max(0.,-(nz))*1.0
            b0=15+16*hh+46*thin; b11=25+24*hh+62*thin; b22=26+21*hh+50*thin
            sh=.80+.34*nx+.5*dd
            r=b0*(1-F)*sh+s0*F*side; gr=b11*(1-F)*sh+s1*F*side; b=b22*(1-F)*sh+s2*F*side
            f=min(1.,fo*1.25); f=f*f*(3-2*f); th_=1-f; aF=min(1.,max(0.,(lace-th_*.92)/.22))*min(1.,fo*3)*(1-.45*far)+.12*far*f
            st=max(0.,lace-.70)*1.5*E*min(1.,60/Z0+.3)     # thin old streaks blown along the surface
            aF=min(.93,aF+st*(1-aF)); lf=.70+.30*max(0.,.35+.6*ny+.5*nx)+.25*dd
            r=r*(1-aF)+168*lf*aF; gr=gr*(1-aF)+180*lf*aF; b=b*(1-aF)+178*lf*aF
            hz_=1-math.exp(-Z0/900.); r=r*(1-hz_)+SK[0,0]*.62*hz_; gr=gr*(1-hz_)+SK[0,1]*.66*hz_; b=b*(1-hz_)+SK[0,2]*.66*hz_
            zc=max(z,8.); out[j,i,0]=(cx+FOC*x/zc-PX[0])*rs; out[j,i,1]=hz*rs+FOC*rs*(HE-y)/zc; out[j,i,2]=zc; out[j,i,3]=r; out[j,i,4]=gr; out[j,i,5]=b; out[j,i,6]=aF
@nb.njit(fastmath=True,cache=True)
def raster(g,img,dep):
    H,N,_=g.shape; h,w,_c=img.shape
    for j in range(H-1):
        for i in range(N-1):
            for q in range(2):
                a=g[j,i]; b=g[j+1,i+1]; c=g[j,i+1] if q==0 else g[j+1,i]
                x0=a[0];y0=a[1];x1=b[0];y1=b[1];x2=c[0];y2=c[1]
                D=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
                if abs(D)<1e-6: continue
                xa=max(0,int(math.ceil(min(x0,x1,x2)))); xb=min(w-1,int(math.floor(max(x0,x1,x2)))); ya=max(0,int(math.ceil(min(y0,y1,y2)))); yb=min(h-1,int(math.floor(max(y0,y1,y2))))
                for yy in range(ya,yb+1):
                    for xx in range(xa,xb+1):
                        u=((xx-x0)*(y2-y0)-(x2-x0)*(yy-y0))/D; v=((x1-x0)*(yy-y0)-(xx-x0)*(y1-y0))/D
                        if u<-1e-4 or v<-1e-4 or u+v>1.0001: continue
                        z=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])
                        if z>dep[yy,xx]+.0: continue
                        dep[yy,xx]=z
                        for k in range(3): img[yy,xx,k]=a[3+k]+u*(b[3+k]-a[3+k])+v*(c[3+k]-a[3+k])
def tex(sheet):
    """brush detail and foam lace taken from the painted sea"""
    s=sheet[690:1010].astype(np.float32).mean(2); m=lambda a:np.block([[a,a[:,::-1]],[a[::-1],a[::-1,::-1]]])
    d=cv2.GaussianBlur(s,(0,0),1.)-cv2.GaussianBlur(s,(0,0),9); d=np.clip(d,-26,26)/26; r=np.random.default_rng(5)
    # lace: ridged, wind-stretched noise that tiles
    n=1024; fy=np.fft.fftfreq(n)[:,None]*n; fx=np.fft.rfftfreq(n)[None]*n; out=0
    for lo,hi,w in ((3,14,.5),(12,40,.32),(36,120,.18)):
        rad=np.hypot(fx*1.7,fy*.8); z=np.fft.irfft2((r.normal(size=(n,n//2+1))+1j*r.normal(size=(n,n//2+1)))*((rad>lo)&(rad<hi)),(n,n)); z/=z.std(); out=out+w*np.exp(-np.abs(z)*1.5)
    q=np.argsort(np.argsort(out.ravel())).reshape(n,n)/n**2
    return m(d).astype(np.float32),q.astype(np.float32)

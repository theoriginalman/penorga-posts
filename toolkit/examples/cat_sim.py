import numpy as np, cv2, math
# 2D fluid: 2 px cells, region x 280..1072, y 560..960 ; starts and ends empty, so it loops
NX,NY=396,200; X0,Y0=280,560; SUB=2; dt=1.6/60
def sm(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
k=.62; CX=502.; KB=1262+(658-850)*k; KX=lambda x:CX+(x-400)*k; KY=lambda y:KB+(y-868)*k
yy,xx=np.mgrid[0:NY,0:NX].astype(np.float32); PX=X0+2*xx; PY=Y0+2*yy
P2=256; Q2=512
kx=np.fft.rfftfreq(Q2)*2*np.pi; ky=np.fft.fftfreq(P2)*2*np.pi; KK=ky[:,None]**2+kx[None]**2; KK[0,0]=1
def project(u,v):
    U=np.zeros((P2,Q2),np.float32); V=U.copy(); U[28:28+NY,58:58+NX]=u; V[28:28+NY,58:58+NX]=v
    a=np.fft.rfft2(U); b=np.fft.rfft2(V); d=(kx[None]*a+ky[:,None]*b)/KK
    return np.fft.irfft2(a-kx[None]*d,s=(P2,Q2))[28:28+NY,58:58+NX].astype(np.float32),np.fft.irfft2(b-ky[:,None]*d,s=(P2,Q2))[28:28+NY,58:58+NX].astype(np.float32)
adv=lambda f,u,v:cv2.remap(f,xx-u*dt,yy-v*dt,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
rng=np.random.default_rng(3); noise=lambda sg:(lambda q:q/q.std())(cv2.GaussianBlur(rng.normal(size=(NY,NX)).astype(np.float32),(0,0),sg))
u=np.zeros((NY,NX),np.float32); v=u.copy(); d=u.copy(); out=np.zeros((360,NY,NX),np.float16); TB=6.2
pul=lambda t,a,b,c,e:float(sm(a,b,t)*(1-sm(c,e,t)))
top=sm(8,60,yy)
n1,n2=noise(7),noise(7)
for f in range(360):
    for s in range(SUB):
        t=f/30+s/60; po=t-TB
        if f%6==0 and s==0: n1=.6*n1+.8*noise(6); n1/=n1.std()
        main=pul(t,TB,TB+.08,7.5,8.7); pre=.30*float(sm(3.0,5.8,t))*(t<5.95)*(.55+.45*math.sin(2*math.pi*4.5*t)); wis=.10*pul(t,8.6,8.9,9.2,9.9); m=main+pre+wis
        spt=pul(t,TB,TB+.08,7.3,8.4)+.42*float(sm(2.0,5.4,t))*(t<5.95)+.14*pul(t,8.4,8.7,9.2,9.9)
        up=50*float(sm(0,.13,po))*(1-float(sm(1.35,2.45,po))) if po>0 else 0
        g=np.exp(-((PX-KX(402))/62)**4-((PY-KY(431))/9)**2)
        if up<6: g=np.exp(-((np.abs(PX-KX(402))-103)/10)**2-((PY-KY(438))/9)**2)   # leaks round the seam
        h=np.exp(-((PX-KX(761))/9)**2-((PY-KY(434))/8)**2)
        d+=dt*(m*g*(22 if up>6 else 6)+spt*h*20)*(1+.45*n1)
        w=np.clip(g*m*1.6,0,1); v+=w*(-270*min(1,m+.15)-v)*.85; u+=w*(((PX-KX(402))/62)*70+40*n1-u)*.6
        w=np.clip(h*min(1,spt)*1.8,0,1); v+=w*(-250*min(1,spt+.1)-v)*.85; u+=w*(130*min(1,spt+.1)-u)*.85
        v-=dt*np.minimum(d,1.2)*215; 
        # curl
        c=cv2.Sobel(v,cv2.CV_32F,1,0,scale=.125)-cv2.Sobel(u,cv2.CV_32F,0,1,scale=.125); a=cv2.GaussianBlur(np.abs(c),(0,0),1); gx=cv2.Sobel(a,cv2.CV_32F,1,0,scale=.125); gy=cv2.Sobel(a,cv2.CV_32F,0,1,scale=.125); l=np.hypot(gx,gy)+1e-3
        u+=dt*14*(gy/l)*c; v-=dt*14*(gx/l)*c
        # the lid is in the way
        ly=KY(438)-up; o=np.exp(-((np.abs(PX-KX(402))/98)**6+(np.abs(PY-(ly-22))/27)**4)); ob=.10 if up>6 else .9; u*=1-o*ob; v*=1-o*ob; d*=1-o*(.0 if up>6 else .25)
        u,v=project(u,v); fr=math.exp(-.55*dt); u=adv(u,u,v)*fr; v=adv(v,u,v)*fr
        d=adv(d,u,v); dec=.36+2.6*(1-top)+(2.2*float(sm(9.6,11.2,t))); d*=np.exp(-dec*dt)
        d=np.clip(d,0,3)
    out[f]=d*(1-float(sm(11.0,11.9,t)))
np.save("/home/claude/wc/cat_steam.npy",out); print("max",out.max(),"end",out[-1].max())

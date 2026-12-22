import sys; sys.path.insert(0,"../toolkit")
from base import *
raw=np.asarray(Image.open("lock_raw.png").convert("RGB"),np.float32)
BODY=cutout(raw,(40,475,315,745)); SH=cutout(raw,(530,815,240,735))
KA=dict(sp=cutout(raw,(885,1115,185,795),holes=[(999,280)]),x0=885,y0=185,cx=999,fy=772)
KB=dict(sp=cutout(raw,(1230,1450,180,795),holes=[(1340,285)]),x0=1230,y0=180,cx=1341,fy=772)
B=quote_poster(["We broke up.","The shared password","is still in denial."],None,y=290)
GND=1150.; KL=.76; KK=.62; X0=455.; AX=208.; NEAR=800.; FAR=1190.
yy0,xx0=np.mgrid[0:H,0:W].astype(np.float32)
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
def ring(t,a,A,tau,w): return A*math.exp(-(t-a)/tau)*math.sin(w*(t-a)) if t>=a else 0.
rm=lambda q,u,v:cv2.remap(q,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
# ---- the hopping key
IN=[.90,1.34,1.78,2.22]; OUT=[4.75,5.17,5.59,6.01]; SD=.36
def kb(t):
    x=FAR; air=0.; d=0; st=(FAR-NEAR)/4
    for a in IN:
        f=min(1,max(0,(t-a)/SD)); x-=st*(f*.75+.25*float(sm(0,1,f)))
        if 0<f<1: air=4*f*(1-f); d=-1
    for a in OUT:
        f=min(1,max(0,(t-a)/SD)); x+=st*(f*.75+.25*float(sm(0,1,f)))
        if 0<f<1: air=4*f*(1-f); d=1
    ang=5*d*air+sum(ring(t,a+SD,-3.2*s,.13,19) for L,s in ((IN,1),(OUT,-1)) for a in L if t<a+1.3)
    ang+=key(t,[(0,0),(2.75,0),(3.15,-8),(3.75,-8),(4.05,0),(4.35,7),(4.72,4),(4.95,0),(12,0)])
    return x,28*air,ang
def ka(t):
    # stands by, glances at the lock, gives up, then leans on it
    a=key(t,[(0,0),(2.75,0),(3.05,-7),(3.7,-7),(4.1,0),(8.5,0),(9.15,10.5),(9.85,10.5),(10.1,3),(10.9,3),(11.6,0),(12,0)])
    a+=1.1*math.sin(TAU*2*t/DUR)*(1-pulse(t,8.5,9,9.8,10.3)); a+=ring(t,9.15,1.0,.2,15)*(t<10.2)
    return AX,0.,a
def draw_key(F,g,fn,t):
    x,up,ang=fn(t); 
    if x>1165: return
    _,_,p=fn(max(0,t-.09)); x2,u2,_=fn(max(0,t-.07)); lag=np.clip((p-ang)*2.4-(x-x2)*.55,-24,24); lift=np.clip((up-u2)*-.8,-12,12)
    s=np.exp(-(((xx0[1120:1180]-x+4)/(26+up*.3))**2+((yy0[1120:1180]-GND)/6)**2))*(.42-.007*up); F[1120:1180]*=1-s[...,None]*np.array((.62,.68,.78),np.float32)
    x0,x1,y0,y1=max(0,int(x-190)),min(W,int(x+190)),720,1165; Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32); a=math.radians(ang); c,z=math.cos(a),math.sin(a)
    dx,dy=(X-x)/KK,(Y-(GND-up))/KK; u=c*dx+z*dy+g["cx"]; v=-z*dx+c*dy+g["fy"]
    e=sm(24,44,np.abs(u-g["cx"]))*sm(362,460,v)*(1-sm(500,540,v)); u=u-lag*e; v=v+lift*e
    over(F,rm(g["sp"],u-g["x0"],v-g["y0"]),x0,y0)
# ---- the padlock
def lock(t):
    br=math.sin(TAU*3*t/DUR)
    th=.7*br+key(t,[(0,0),(1.3,0),(1.75,5),(2.3,5.5),(2.62,-2),(3.0,6),(4.5,6),(6.2,10),(7.9,10),(9.3,-1.5),(9.95,-1.5),(10.25,7),(10.75,7),(11.35,0),(12,0)])
    th+=ring(t,2.95,2.0,.35,11)*(t<5)+(ring(t,11.05,1.2,.18,17)*(1-float(sm(11.6,12,t))))
    if t>9.15: th+=ring(t,9.15,1.3,.2,15)*(t<10.3)
    L=key(t,[(0,0),(2.42,0),(2.60,168),(2.72,142),(2.86,150),(6.9,150),(7.15,162),(7.4,150),(8.1,150),(8.75,92),(9.0,88),(9.5,0),(10.12,0),(10.28,44),(10.82,44),(11.05,0),(12,0)])
    ph=key(t,[(0,0),(2.5,0),(2.72,-20),(2.88,-13),(4.6,-13),(5.4,-9),(6.9,-9),(7.15,-15),(7.45,-9),(8.05,-9),(8.7,0),(12,0)])
    ph+=4.2*math.sin(TAU*2.2*(t-3.0))*pulse(t,3.0,3.2,4.0,4.4)      # an eager little wave
    up=22*(4*f*(1-f) if 0<(f:=(t-2.5)/.34)<1 else 0)
    return th,L,ph,up
def draw_lock(F,t):
    th,L,ph,up=lock(t); R=195.; a=math.radians(th); px=X0+R*KL*a; py=GND-R*KL-up
    s=np.exp(-(np.abs((xx0[1120:1185]-px)/84)**2.6+((yy0[1120:1185]-GND)/8.5)**2))*(.44-.008*up); F[1120:1185]*=1-s[...,None]*np.array((.62,.68,.78),np.float32)
    x0,x1,y0,y1=int(px-260),int(px+260),540,1165; Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32); c,z=math.cos(a),math.sin(a)
    dx,dy=(X-px)/KL,(Y-py)/KL; u=c*dx+z*dy+257; v=-z*dx+c*dy+526
    over(F,rm(BODY,u-40,v-315),x0,y0)
    b=math.radians(ph); c,z=math.cos(b),math.sin(b); p,q=u-157,v-350; us=c*p+z*q+157; vs=-z*p+c*q+350+70+L
    r=us-261.5; ar=np.abs(r); sr=np.where(ar<83.5,ar*73.5/83.5,np.where(ar<125.5,73.5+(ar-83.5)*49/42,ar-3)); ux=671+np.sign(r)*sr
    vs=np.where((r>0)&(vs>520),vs+171,vs)          # the free leg is the short one
    S=rm(SH,ux-530,vs-240)
    lip=350+9.5*np.sqrt(np.clip(1-((np.where(u<261,u-157,u-366))/27)**2,0,1)); S[...,3]*=1-sm(-.9,.9,(v-lip)*KL)
    S[...,:3]*=(1-.42*sm(322,358,v))[...,None]
    over(F,S,x0,y0)
def frame(t):
    t=t%DUR; F=B.copy(); draw_key(F,KB,kb,t); draw_key(F,KA,ka,t); draw_lock(F,t); return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[.2,2.66,8.0]); T=[0,1.1,1.5,2.0,2.48,2.6,2.8,3.4,4.3,4.95,5.8,7.15,8.4,9.2,9.6,10.5]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[540:1200],(480,293),interpolation=cv2.INTER_AREA) for x in T[i:i+4]]) for i in range(0,16,4)])).save("z.png")
        Image.fromarray(np.hstack([frame(3.4)[540:1200],frame(9.2)[540:1200]])).save("e.png")
    else: run(frame,"lock.wav","password-denial.mp4")

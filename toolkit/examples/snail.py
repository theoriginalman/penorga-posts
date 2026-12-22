import sys; sys.path.insert(0,"../toolkit")
from base import *
raw=np.asarray(Image.open("snail_raw.png").convert("RGB"),np.float32)
S1=cutout(raw,(185,575,45,400),22); S2=cutout(raw,(945,1335,45,400),22)[:,:].copy()
B1=cutout(raw,(225,1330,418,668),20); B2=cutout(raw,(225,1315,695,965),20)[:,::-1].copy()
# both snails are built facing right; the grey one is painted facing left and only mirrored back when placed
SN=[dict(sh=S1,b=B1,bx=225,by=418,gy=645,x0=240,x1=1311,sx=379-185,sb=380-45),
    dict(sh=S2,b=B2,bx=0,by=695,gy=943,x0=1315-1297,x1=1315-241,sx=1141-945,sb=381-45)]
for s in SN: s["sh"][...,:3]=np.clip(s["sh"][...,:3],0,255)
B=quote_poster(["\u201cWe should meet soon\u201d is how","adults say goodbye."],None,y=325)
K,KS,GND,AX=.40,.51,1048.,233.
Y0,Y1,WX=800,1080,600; YY,XX=np.mgrid[Y0:Y1,0:WX].astype(np.float32)
def key(t,ks):
    t=t%DUR
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
R=[[(0,.27),(.9,.27),(3.2,-.03),(4.15,-.03),(4.85,1),(6.3,1),(7.3,.44),(8.1,.36),(8.75,1),(10.2,1),(11.7,.27),(12,.27)],
   [(0,.27),(1.05,.27),(3.3,-.03),(4.22,-.03),(4.95,1),(8.45,1),(9.5,.44),(10.4,.36),(11.7,.27),(12,.27)]]
FE=[[(0,1),(4.0,1),(4.18,.25),(4.6,0),(6.55,0),(7.4,1),(8.0,1),(8.18,.25),(8.5,0),(10.6,0),(11.5,1),(12,1)],
    [(0,1),(4.07,1),(4.25,.25),(4.65,0),(8.7,0),(9.6,1),(12,1)]]
def spine(s,r,t,i):
    """screen x and height factor for every source column"""
    n=s["x1"]-s["x0"]+1; u=np.arange(n)*1070/(n-1)          # 0 tail tip .. 1070 nose
    head=sm(900,985,u); tail=1-sm(420,500,u)
    d=K*(tail*(.80-.52*max(0,r))+(1-tail)*(1-head)*(1-.93*r)+(1-tail)*head*1.0)
    cr=pulse(t,.9,1.4,2.8,3.3)*(1-abs(r))+.35*(0<r<.98); d=d*(1+.10*cr*np.sin(u/52-TAU*1.25*t+i))
    x=np.cumsum(d); x+=AX-np.interp(455,u,x); h=K*(1-.50*max(0,r)*sm(250,600,u)-.35*max(0,r)*(1-sm(250,600,u)))*(1+.025*cr*np.sin(u/52-TAU*1.25*t+i+1))
    return u,x,h
def tent(L,p,an,ln,bend,w,eye):
    KK=4; pts=[]; x,y=p; a=an; N=14
    for j in range(N+1):
        pts.append((x,y)); a2=a+bend*(j/N)**1.5; x+=ln/N*math.sin(a2); y-=ln/N*math.cos(a2)
    for j in range(N): cv2.line(L,(int(pts[j][0]*KK),int((pts[j][1]-Y0)*KK)),(int(pts[j+1][0]*KK),int((pts[j+1][1]-Y0)*KK)),255,max(4,int(w*(1.7-.95*(j/N)**.6)*KK)),cv2.LINE_AA)
    return pts[-1]
def snail(i,t):
    s=SN[i]; r=key(t,R[i]); f=key(t,FE[i]); u,x,h=spine(s,r,t,i); p=TAU*t/DUR
    out=np.zeros((Y1-Y0,WX,4),np.float32)                    # premultiplied layer
    def put(q,a):
        a=a[...,None]; out[...,:3]=out[...,:3]*(1-a)+q*a; out[...,3:]=out[...,3:]*(1-a)+a
    # contact shadow
    xa,xb=x[0],x[-1]-22*(1-max(0,r)); xa,xb=min(xa+16,AX-70),max(xb,AX+70); put(np.zeros(3,np.float32)+np.array((120,104,92),np.float32),.30*np.exp(-(np.abs((XX-(xa+xb)/2)/((xb-xa)/2))**4+((YY-GND-1)/6)**2)))
    # shell pose: rides up when out, drops with a bounce when in
    c=[4.85,4.95][i]; cl=[c]+([8.75] if i==0 else []); b=0.
    for z in cl:
        v=t-z+.12
        if 0<v<1: b+=5*math.exp(-v/.16)*abs(math.sin(13*v))
    lift=19*(1-float(sm(.62,1,r)))+b; tip=math.radians(5.5*(1-max(0,r))-2+(2.2*math.sin(TAU*1.3*t)*pulse(t,1.0,1.5,2.7,3.2))+(3.0*math.exp(-abs((t-c-.3)/.25))*math.sin(18*(t-c))))
    cx,cy=AX-3+7*(1-max(0,r)),GND+2-lift; cs,sn=math.cos(tip),math.sin(tip)
    qx=(cs*(XX-cx)+sn*(YY-cy))/KS+s["sx"]; qy=(-sn*(XX-cx)+cs*(YY-cy))/KS+s["sb"]
    sh=cv2.remap(s["sh"],qx.astype(np.float32),qy.astype(np.float32),cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    a=sh[...,3]/255; put(sh[...,:3],a)
    hole=(1-sm(.88,1.04,np.sqrt(((qx-(s["sx"]+80))/80)**2+((qy-(s["sb"]-20))/33)**2)))*(qx>s["sx"]-6)
    # body
    ux=np.interp(XX[0],x,u,left=-99,right=1200); hh=np.interp(XX[0],x,h); bx=np.interp(ux,[0,1070],[s["x0"]-s["bx"],s["x1"]-s["bx"]],left=-50,right=5000)
    g=1.5*np.sin(p*2+i); my=s["gy"]-s["by"]-(GND-YY)/hh[None]-0*g
    q=cv2.remap(s["b"],np.repeat(bx[None],Y1-Y0,0).astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    dark=1-.5*float(sm(.72,.97,r))*hole; body=q[...,:3]*dark[...,None]; ba=q[...,3]/255*(1-float(sm(.90,.99,r)))
    # feelers: far pair first, near pair after the head
    P=lambda su,sh_:(float(np.interp(su,u,x)),GND-sh_*float(np.interp(su,u,h)))
    near=pulse(t,2.6,3.4,3.95,4.15); quiv=.05*near*math.sin(TAU*8*t+i)
    base=(222,199,160) if i==0 else (190,178,169)
    def feel(su,sy,an,ln,bend,w,eye,dk):
        if f<.03 or r>.93: return
        l=ln*f*(1+.24*near); L=np.zeros(((Y1-Y0)*4,WX*4),np.uint8); e=tent(L,P(su,sy),an,l,bend,w,eye)
        if eye: cv2.circle(L,(int(e[0]*4),int((e[1]-Y0)*4)),int(3.7*4),255,-1,cv2.LINE_AA)
        a=cv2.resize(L,(WX,Y1-Y0),interpolation=cv2.INTER_AREA).astype(np.float32)/255; edge=np.clip(cv2.GaussianBlur(a,(0,0),1.1)-.55*a,0,1)*a
        col=np.array(base,np.float32)*dk; put(col*(1-.20*edge[...,None]),a*.97)
        if eye:
            L[:]=0; cv2.circle(L,(int((e[0]+.7)*4),int((e[1]-.4-Y0)*4)),int(2.3*4),255,-1,cv2.LINE_AA); put(np.array((44,34,30),np.float32),cv2.resize(L,(WX,Y1-Y0),interpolation=cv2.INTER_AREA).astype(np.float32)/255)
    sw=.13*math.sin(3*p+i*1.7)+.08*math.sin(5*p+i); lk=.55+.55*near
    feel(1012,196,lk-.24+sw*.8,46,.18,3.4,True,.86)
    put(body,ba)
    feel(1040,192,lk+.05+sw+quiv,50,.20,3.8,True,1.0); feel(1052,166,1.8+.5*sw+quiv,16,.25,3.0,False,.93)
    a2=a*(1-hole); put(sh[...,:3],a2)
    return out
def frame(t):
    t=t%DUR; F=B.copy(); L=snail(0,t); F[Y0:Y1,:WX]=F[Y0:Y1,:WX]*(1-L[...,3:])+L[...,:3]
    L=snail(1,t)[:,::-1]; F[Y0:Y1,W-WX:]=F[Y0:Y1,W-WX:]*(1-L[...,3:])+L[...,:3]
    return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[0,2.2,3.7]); Image.fromarray(np.vstack([np.hstack([frame(x)[870:1140] for x in z]) for z in ((0,3.75),(4.3,4.6),(5.4,7.0),(8.0,9.2),(10.3,11.2))])).save("z.png"); Image.fromarray(frame(3.75)[880:1130,120:960]).resize((1680,500),Image.LANCZOS).save("n.png")
    else: run(frame,"snail.wav","meet-soon-snails.mp4")

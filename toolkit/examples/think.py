import sys; sys.path[:0]=["../toolkit"]
from base import *
OUT="Penorga_Think_Too_Much"; PG=np.array((250,247,240),np.float32); P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy()
X0,X1,Y0,Y1=200,900,470,1200; PW,PH=X1-X0,Y1-Y0; A8=P[Y0:Y1,X0:X1].copy(); yy,xx=np.mgrid[Y0:Y1,X0:X1].astype(np.float32); rng=np.random.default_rng(21)
# ---- lift the painted thread and the red dot off the drawing; both are redrawn so they can move
TX=509.; m=np.zeros((PH,PW),np.uint8); m[892-Y0:1066-Y0,int(TX)-5-X0:int(TX)+6-X0]=255; B8=cv2.inpaint(A8,m,5,cv2.INPAINT_TELEA)
D=(508,1084); dr=(slice(D[1]-16-Y0,D[1]+17-Y0),slice(D[0]-16-X0,D[0]+17-X0)); DOT=np.clip(A8[dr].astype(np.float32)/PG,0,1); B8[dr]=PG.astype(np.uint8); B8[1000-Y0:1066-Y0,int(TX)-7-X0:int(TX)+8-X0]=PG.astype(np.uint8); BASE=B8.astype(np.float32)
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
TOUCH=5.3
busy=lambda t:key(t,[(0,.75),(3.8,1.),(TOUCH,1.),(7.0,.0),(9.3,.0),(11.4,.65),(12,.75)])
end=lambda t:key(t,[(0,985),(1.1,985),(2.1,1040),(2.8,1022),(3.7,1062),(4.4,1050),(TOUCH,1078),(9.3,1078),(10.7,985),(12,985)])
# time runs fast while the thoughts race and slows when they quieten, a whole number of turns per loop
tt=np.linspace(0,DUR,1201); sp=np.array([.16+busy(x) for x in tt]); tau=np.concatenate([[0],np.cumsum((sp[1:]+sp[:-1])/2)]); tau/=tau[-1]; turn=lambda t:float(np.interp(t,tt,tau))
C=np.array((541.,712.)); al=math.radians(-17)
w=(1-sm(775,900,yy+.22*np.clip(500-xx,0,200)))*(1-np.exp(-(((xx-420)/62)**2+((yy-880)/62)**2)))
rad=np.hypot((xx-C[0])/255,(yy-C[1])/190)
# ---- running thoughts: closed scribbles, each with a stroke racing along it
TH=[]; th=np.linspace(0,TAU,361)[:-1]
for i in range(64):
    k=rng.integers(1,3); r=rng.uniform(.38,1.06) if i%2 else rng.uniform(.62,1.24); q=[(int(rng.integers(2,6)),rng.uniform(.07,.24),rng.uniform(0,TAU)) for _ in range(3)]; s=rng.choice((-1,1)); ph=rng.uniform(0,TAU)
    R=r*(1+sum(a*np.cos(n*th+p) for n,a,p in q)); ex,ey=.88+rng.uniform(-.18,.14),.86+rng.uniform(-.2,.14); x=R*np.cos(s*k*0+th*s+ph)*205*ex; y=R*np.sin(th*s+ph)*150*ey+18*np.sin(3*th+ph)
    TH.append((np.stack([x,y],1).astype(np.float32),int(rng.integers(2,6)),rng.uniform(0,1),rng.uniform(.16,.42),i%2,rng.uniform(.5,1)))
def strokes(F,t,b,calm):
    dark=np.zeros((PH,PW),np.uint8); lite=dark.copy(); red=dark.copy(); u=turn(t); g=1+.07*b; ca,sa=math.cos(al),math.sin(al)
    for i,(p,cy,o,ln,kind,a) in enumerate(TH):
        h=(u*cy+o)%1; n=int(360*ln); ix=(int(h*3600)/10-np.arange(n+1))%360; i0=ix.astype(int); f=(ix-i0)[:,None]; q=p[i0]*(1-f)+p[(i0+1)%360]*f; X=C[0]+(q[:,0]*ca-q[:,1]*sa)*g-X0; Y=C[1]+(q[:,0]*sa+q[:,1]*ca)*g-Y0
        ok=~((Y+Y0>815)&(X+X0<492))&(Y+Y0<905); tp=np.minimum(1,np.arange(n+1)/14)*np.clip(1-np.arange(n+1)/n,0,1)**.7*a; im=lite if kind else dark
        pts=np.round(np.stack([X,Y],1)*16).astype(np.int32)
        for j in range(0,n):
            if ok[j] and ok[j+1]:
                v=int(255*tp[j]); 
                if v>8:
                    cv2.line(im,tuple(map(int,pts[j])),tuple(map(int,pts[j+1])),v,1,cv2.LINE_AA,4)
                    if kind and i%6==1 and calm>0: cv2.line(red,tuple(map(int,pts[j])),tuple(map(int,pts[j+1])),v,1,cv2.LINE_AA,4)
    k=(lite/255.*(.34+.22*b)).astype(np.float32)[...,None]; F=F*(1-k)+np.array((205,199,186),np.float32)*k
    k=(dark/255.*(.10+.62*b)).astype(np.float32)[...,None]; F=F*(1-k)+np.array((38,37,34),np.float32)*k
    if calm>0: k=np.clip(cv2.GaussianBlur(red,(0,0),.7)/255.*1.05*calm,0,1).astype(np.float32)[...,None]; F=F*(1-k)+np.array((196,58,48),np.float32)*k
    return F
# ---- red that soaks into the paper
n1=cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),15); n1/=n1.std(); n2=cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),4); n2/=n2.std(); gr=cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),1.); gr/=gr.std()
bd=np.hypot((xx-D[0]-10)/1.22,yy-D[1]+18)
body_=np.zeros((PH,PW),np.uint8); cv2.fillPoly(body_,[np.round((np.array([(497,940),(496,975),(486,992),(452,1010),(430,1024),(420,1046),(420,1160),(696,1160),(690,1050),(676,1012),(655,992),(600,968),(566,940)],np.float32)-(X0,Y0))*16).astype(np.int32)],255,cv2.LINE_AA,4)
di=cv2.distanceTransform((body_>127).astype(np.uint8),cv2.DIST_L2,5); chest=sm(0,16,di)*sm(955,1040,yy)*(1-sm(1070,1165,yy)); W1=n1*11+n2*3
def bloom(F,r,a):
    if a<=0 or r<=2: return F
    g_=min(1,max(0,r-16)/45); bd_=np.hypot((xx-D[0]-10*g_)/1.22,yy-D[1]+18*g_); q=np.clip(1-(bd_+(n1*7+n2*1.5)*g_)/(r*1.55),0,1); k=q*q*(3-2*q)*(.60+.05*n1+.018*gr)*a*chest; k=np.clip(k,0,.62)[...,None]; return F*(1-k*np.array((.07,.52,.50),np.float32))
beat=lambda x:math.exp(-((x-.12)/.06)**2)+.6*math.exp(-((x-.36)/.07)**2)
def frame(t):
    t=t%DUR; b=busy(t); p=TAU*t/DUR; u=TAU*turn(t); calm=float(sm(6.2,7.4,t))*(1-float(sm(9.0,10.3,t)))
    # the tangle swells while it races and settles when it quietens; the face never moves
    s=1+(.055*(b-.55)+.008*math.sin(4*p))*w; ch=(1.1+2.3*b)*w*np.clip(rad,.25,1.3); dx=ch*np.sin(yy/26+3*u)+ch*.7*np.sin(xx/19-4*u+1); dy=ch*np.cos(xx/24-3*u)+ch*.7*np.sin(yy/17+4*u)
    F=cv2.remap(BASE,(C[0]+(xx-C[0])/s+dx-X0).astype(np.float32),(C[1]+(yy-C[1])/s+dy-Y0).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); F=strokes(F,t,b,calm)
    # the heart
    v=t-TOUCH; on=float(sm(0,.5,v))*(1-float(sm(9.2,10.4,t))); hb=beat(t%1.0 if v<0 or t>10.4 else v%1.0); r=(18+74*(1-math.exp(-max(0,v-.15)/1.05)))*float(sm(.05,.6,v))*(1-.85*float(sm(9.0,11.0,t))); F=bloom(F,r*(1+.035*hb*on),on)
    z=1+(.05+.22*on)*hb+.18*on; M=np.array([[z,0,16.5*(1-z)],[0,z,16.5*(1-z)]],np.float32); big=cv2.copyMakeBorder(DOT,12,12,12,12,cv2.BORDER_CONSTANT,value=(1,1,1)); M=np.array([[z,0,28.5*(1-z)],[0,z,28.5*(1-z)]],np.float32); q=cv2.warpAffine(big,M,(57,57),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(1,1,1)); s_=(slice(D[1]-28-Y0,D[1]+29-Y0),slice(D[0]-28-X0,D[0]+29-X0)); F[s_]*=q
    # the thread feels its way down, hangs like a thread, and goes red from the heart upward
    e=end(t); Y=np.linspace(880,e,60); f=(Y-880)/198; free=1-float(sm(TOUCH-.6,TOUCH,t))*(1-float(sm(9.3,10.0,t))); X=TX-.6*np.sin(f*5)+f**1.5*free*(4.2*math.sin(5*p)+1.6*math.sin(9*p+1))+f*(D[0]-TX)*(1-free); im=np.zeros((PH,PW),np.uint8); cv2.polylines(im,[np.round(np.stack([X-X0,Y-Y0],1)*16).astype(np.int32)],False,255,1,cv2.LINE_AA,4); im=cv2.GaussianBlur(im,(0,0),.55); k=np.clip(im/255.*1.35,0,.9)[...,None].astype(np.float32); up=D[1]-215*float(sm(.15,1.5,v))*(1-float(sm(9.0,9.6,t))); c=sm(up-14,up+14,yy)[...,None]*(1. if v>0 else 0.); F=F*(1-k)+(np.array((36,35,33),np.float32)*(1-c)+np.array((186,44,38),np.float32)*c)*k
    O=P.copy(); O[Y0:Y1,X0:X1]=np.clip(F+.5,0,255).astype(np.uint8); return O
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[0,4.5,8]); T=[0,2.1,3.7,5.2,5.9,6.8,8.4,9.8,11.2]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[480:1190,230:870],(560,621),interpolation=cv2.INTER_AREA) for x in T[i:i+3]]) for i in range(0,9,3)])).save("z.png")
        Image.fromarray(np.hstack([frame(x)[500:1190,250:850] for x in (3.7,8.4)])).save("e.png")
    else: run(frame,"think.wav",OUT+".mp4")

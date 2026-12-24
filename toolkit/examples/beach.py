import sys; sys.path[:0]=["../toolkit"]
from base import *
import book_page
book_page.still("beach_raw.png",(0,0,1536,1024),["Nobody else remembers","that embarrassing thing you did."],None,"Penorga_Nobody_Else_Remembers.png")
P=np.asarray(Image.open("Penorga_Nobody_Else_Remembers.png").convert("RGB"),np.float32).copy(); X0,Y0,PW,PH=64,548,952,635
A=P[Y0:Y0+PH,X0:X0+PW].copy(); yy,xx=np.mgrid[0:PH,0:PW].astype(np.float32); rng=np.random.default_rng(5); S=952/1536
# ---- where the painted wave ends: last bright foam pixel in every column
g=cv2.GaussianBlur(A,(0,0),1.2); foam=(g.min(2)>178); E0=np.array([np.where(foam[180:290,x])[0].max()+181 if foam[180:290,x].any() else 245 for x in range(PW)],np.float32); E0=np.array([np.median(np.pad(E0,9,"edge")[i:i+19]) for i in range(PW)],np.float32); E0=cv2.GaussianBlur(E0[None],(0,0),2.5)[0]+2
# ---- bare sand everywhere, and the shallow water that lies over it
cut=298; TT=A[cut:].copy(); low=cv2.GaussianBlur(TT,(0,0),28,borderType=cv2.BORDER_REPLICATE); tex=TT/low; n_=len(TT)
up=np.ones_like(A); up[:n_]=tex[:, ::-1]; dn_=np.ones_like(A); dn_[cut:]=tex
m=sm(cut+3,cut+36,yy)[...,None]; light=cv2.resize(cv2.GaussianBlur(low,(0,0),12,borderType=cv2.BORDER_REPLICATE),(PW,PH),interpolation=cv2.INTER_CUBIC)
SAND=(up*(1-m)+dn_*m)*light
w=(1-sm(118,285,yy))[...,None]; B1=A[np.clip(yy-84,0,634).astype(int),(PW-1-xx).astype(int)]; B1=B1*(cv2.GaussianBlur(A,(0,0),40)[150:151]/cv2.GaussianBlur(B1,(0,0),40)); m2=np.clip(sm(112,176,yy+14*np.sin(xx/38)+9*np.sin(xx/15+1)),0,1)[...,None]; SEA=A*(1-m2)+B1*m2
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
# ---- the wave: how far the edge has come, column by column
bump=np.sin(np.arange(PW)/PW*TAU*1.0+.7)*.055+np.sin(np.arange(PW)/PW*TAU*2.3+2.)*.035+np.sin(np.arange(PW)/PW*TAU*4.1)*.014
def reach(t):          # the edge starts far above the picture, comes all the way down, and leaves again
    t=t%DUR; x=np.arange(PW)/PW*TAU; u=np.clip((t-5.30-.15*np.sin(x*.9+1.))/2.35,0,1); up=1-(1-u)**2.2; v=np.clip((t-7.75)/3.35,0,1); dn=1-v*v*(3-2*v); k=up*dn
    return -300+642*k*(1+bump*.55*k)+3.0*np.sin(np.arange(PW)/70+2*TAU*t/DUR)*k
TOP=max(range(560,1000),key=lambda i:reach(i/100).mean())/100
# ---- marks pressed into the sand, as light and shade only
R=np.asarray(Image.open("prints_raw.png").convert("RGB"),np.float32); flat=cv2.GaussianBlur(R,(0,0),70); bad=np.zeros(R.shape[:2],np.float32); bad[300:660,0:]=0; RT=np.clip(R/np.median(R.reshape(-1,3),0),.35,1.6)
RT=RT/cv2.GaussianBlur(np.where((np.abs(np.mgrid[0:1024,0:1536][0]-490)<175)[...,None],1.,RT).astype(np.float32),(0,0),50)
def soft(x0,x1,y0,y1,f=9): Y,X=np.mgrid[0:1024,0:1536].astype(np.float32); return sm(x0-f,x0+f,X)*(1-sm(x1-f,x1+f,X))*sm(y0-f,y0+f,Y)*(1-sm(y1-f,y1+f,Y))
CY=332.; KM=1.2
def stamp(box,cx,cy,x,y,rot,k=1.):          # returns a full-size shading layer
    mk=soft(*box)[...,None]; q=np.log(RT)*mk; c,s=math.cos(math.radians(rot))*S*k,math.sin(math.radians(rot))*S*k; M=np.array([[c,-s,x-c*cx+s*cy],[s,c,y-s*cx-c*cy]],np.float32)
    return cv2.warpAffine(cv2.GaussianBlur(q.astype(np.float32),(0,0),.7),M,(PW,PH),flags=cv2.INTER_LINEAR)
FT={"L1":((12,92,426,526),50,476),"R2":((130,234,434,516),183,476),"L3":((270,356,424,524),313,475),"R4":((394,494,430,512),445,471),"R7":((1122,1216,434,520),1170,478),"R8":((1218,1312,438,520),1266,479)}
off=18
STEPS=[("L1",20,-off,46,.35),("R2",97,off,28,.82),("L3",174,-off,46,1.29),("R4",251,off,28,1.76),("L1",325,-off,44,2.20),("L3",752,-off,42,4.05),("R7",810,off,22,4.27),("L1",868,-off,40,4.49),("R8",930,off,22,4.70)]
LAY=[(stamp(FT[n][0],FT[n][1],FT[n][2],x,CY+dy,r,KM),t0) for n,x,dy,r,t0 in STEPS]
base=lambda box:stamp(box,1000,488,612,CY,0,KM)
SLIP=base((655,760,425,515)); SKID=base((748,908,446,528)); DENT=base((872,1122,392,574)); H1=base((976,1082,312,404)); H2=base((992,1092,566,656))
def marks(t):
    L=np.zeros((PH,PW,3),np.float32)
    for q,t0 in LAY:
        if t>=t0: L+=q*float(sm(t0,t0+.13,t))
    L+=SLIP*float(sm(2.62,2.74,t)); L+=SKID*(1-sm(-14,14,xx-(432+140*float(sm(2.72,2.98,t)))))[...,None]*float(t>2.7)
    L+=DENT*float(sm(2.93,3.06,t)); L+=H1*float(sm(3.02,3.13,t)); L+=H2*float(sm(3.05,3.16,t)); return L*1.12
gr=[(rng.uniform(0,TAU),rng.uniform(60,210),rng.uniform(.28,.62),rng.uniform(.9,1.9),rng.uniform(.55,1.25)) for _ in range(70)]
def grains(F,t):
    if not 2.98<t<3.7: return
    u=t-2.98
    for a,v,life,r,c in gr:
        if u<life:
            f=u/life; d=62+v*u*(1-.35*f); x=612+math.cos(a)*d*1.05; y=CY+math.sin(a)*d*.8-60*f*(1-f)*life*2; al=.85*(1-f**3); X,Y=int(x),int(y)
            if 3<X<PW-4 and 3<Y<PH-4: s=(slice(Y-3,Y+4),slice(X-3,X+4)); k=(np.clip(r+.5-np.hypot(xx[s]-x,yy[s]-y),0,1)*al)[...,None]; F[s]=F[s]*(1-k)+np.array((176,146,104),np.float32)*c*k
ft=cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),9); ft/=ft.std()
fine=cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),2.2); fine/=fine.std()
def frame(t):
    t=t%DUR; re=reach(t); E=E0+re; F=SAND.copy()
    # marks last until the water has been over them
    if t<9: 
        L=marks(t); a=E0+reach(min(t,TOP)); b=E0+reach(min(max(t-.6,0),TOP)); vis=1-np.where(yy<b[None],1,np.clip((a[None]-yy)/np.maximum(a-b,1)[None],0,1)*(yy<a[None])); F*=np.exp(L*vis[...,None])
    grains(F,t)
    # wet sand left behind, slowly drying
    tt=t if t>5.3 else t+DUR; mx=E0+reach(min(tt,TOP)) if tt<DUR+5 else E0; wet=np.clip((mx[None]+3-yy)/10,0,1)*(1-float(sm(9.6,12.25,tt)))*(tt>5.3); sh=wet*np.clip(.5+.10*ft,0,1)
    F*=(1-.17*wet)[...,None]; F+=(sh*14)[...,None]*np.array((.75,.98,1.1),np.float32)
    ln=np.exp(-((yy-(mx[None]-4+1.5*ft))/3.4)**2)*np.clip(.55+.22*ft+.16*fine,0,1)*float(sm(7.8,8.4,tt)*(1-sm(8.8,11.4,tt)))*.38; F=F*(1-ln[...,None])+np.array((240,240,232),np.float32)*ln[...,None]
    # shallow water, clear near the edge and deeper toward the sea
    d=E[None]-yy; q=TAU*t/DUR; wob=2.2*np.sin(yy/17+xx/60+3*q)+1.6*np.sin(xx/23-yy/31-2*q); dm=float(E.mean())-yy; far=sm(20,430,d); w=sm(300,450,dm)[...,None]; film=cv2.remap(SAND,(xx+wob*1.3).astype(np.float32),(yy+wob).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    film=film*(1-.42*far)[...,None]*np.array((.80,.93,.95),np.float32)+np.array((14,44,46),np.float32)*(.35+.9*far)[...,None]
    cx_=np.clip(np.sin((xx+22*np.sin(yy/40+q))/31+2*q)+np.sin((yy*1.5+18*np.sin(xx/47-q))/24-2*q)-1.05,0,1); film+=(cx_*16*(1-.5*far))[...,None]
    sx,sy=xx+wob*.8,yy+wob*.7; sea=cv2.remap(SEA.astype(np.float32),sx.astype(np.float32),np.maximum(588-dm+wob*.7,0).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); W_=film*(1-w)+sea*w
    # the painted foam travels with the edge, and trails its lace behind it
    stretch=1+.55*np.clip((re+300)/640,0,1)[None]; sd=np.where(d<34,d,34+(d-34)/stretch); vy=E0[None]-sd+wob*.5*sm(4,40,d); band=cv2.remap(A,(xx+wob*.7*sm(4,40,d)).astype(np.float32),vy.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    go=1.; white=np.clip((band.min(2)-128)/75,0,1); body=1-sm(105,175,sd); al=body*((1-go)+go*np.maximum(white,(1-sm(5,14,d)))*(1-.35*sm(40,150,d))); W_=W_*(1-al[...,None])+band*al[...,None]
    sd2=E0[None]-(d-150)/1.7; b2=cv2.remap(A,(xx*.93+31+wob).astype(np.float32),sd2.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); a2=np.clip((b2.min(2)-140)/80,0,1)*sm(158,190,d)*(1-sm(270,350,d))*.42*sm(-120,60,re)[None]; W_=W_*(1-a2[...,None])+b2*a2[...,None]
    # thin shadow just ahead of the foam
    F*=(1-.24*np.exp(-np.clip(-d-1,0,99)/4.5)*(d<3))[...,None]; c=np.clip(d+.5,0,1)[...,None]; F=F*(1-c)+W_*c
    O=P.copy(); O[Y0:Y0+PH,X0:X0+PW]=F; return np.clip(O,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[0.1,5.1,6.6]); T=[0,2.3,2.9,3.2,5.1,5.7,6.1,6.6,7.7,9.0,10.0,11.4]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[548:1183,64:1016],(660,440),interpolation=cv2.INTER_AREA) for x in T[i:i+3]]) for i in range(0,12,3)])).save("z.png")
        Image.fromarray(np.hstack([frame(0)[548:1183,64:1016],frame(6.5)[548:1183,64:1016]])).save("e.png")
    else: run(frame,"beach.wav","Penorga_Nobody_Else_Remembers.mp4")

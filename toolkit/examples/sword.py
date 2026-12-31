import sys; sys.path[:0]=["../toolkit"]
from base import *
MODE=sys.argv[1] if len(sys.argv)>1 else ""
OUT="Penorga_Sheathed_Sword"; X0,Y0,PW,PH=64,548,952,635; G=.80; CX,CY,CW,CH=98,84,1320,880; K=PW/CW
P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); raw=np.asarray(Image.open("sword_raw.png").convert("RGB")).astype(np.float32)
bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s); GAM=255*(np.arange(0,2561)/2560.)**G
# doorway in painting pixels
DX0,DX1,DY0,DY1=404,1132,CY,572; V=raw[DY0:DY1,DX0:DX1].copy(); VH,VW=V.shape[:2]; ia,ib,ic=426-DX0,1109-DX0,554-DY0; V=cv2.copyMakeBorder(V[:ic,ia:ib],0,VH-ic,ia,VW-ib,cv2.BORDER_REFLECT_101); yy,xx=np.mgrid[0:VH,0:VW].astype(np.float32); px,py=xx+DX0,yy+DY0
def poly(pts,s=0): m=np.zeros((VH*2,VW*2),np.uint8); cv2.fillPoly(m,[np.round((np.array(pts,np.float32)-(DX0,DY0))*2).astype(np.int32)],255); m=cv2.resize(m,(VW,VH),interpolation=cv2.INTER_AREA)/255.; return bl(m,s) if s else m.astype(np.float32)
DOOR=poly([(423.5,0),(1112,0),(1112,557.5),(423.5,557.5)],.6)
# ---- take the painted rain away: it leans against the wind
def derain(V):
    out=V.clip(0,255).astype(np.uint8)
    for it in range(2):
        g=out.astype(np.float32).mean(2); th=g-cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((1,7))); best=np.zeros_like(g); oth=np.zeros_like(g)
        for a in (56,60,64,68):
            k=np.zeros((25,25),np.float32); d=(math.cos(math.radians(a)),-math.sin(math.radians(a))); cv2.line(k,(int(round(12-11*d[0])),int(round(12-11*d[1]))),(int(round(12+11*d[0])),int(round(12+11*d[1]))),1.,1); k/=k.sum(); best=np.maximum(best,cv2.filter2D(th,-1,k)); oth=np.maximum(oth,cv2.filter2D(th,-1,k[:,::-1]))
        dkf=np.clip((62-bl(g,4))/20,0,1); m=((best>oth*1.25+2.3+3.2*dkf)&(th>2.2+3*dkf)).astype(np.uint8); m=cv2.dilate(m,np.ones((3,3))); out=cv2.inpaint(out,m,3,cv2.INPAINT_TELEA)
    return out.astype(np.float32)
Vd=derain(V); L=Vd.mean(2)
# ---- pieces: sky, land, two tall pines
RID=[(423,157),(440,158),(455,170),(462,162),(478,166),(487,196),(494,225),(512,228),(540,240),(560,250),(566,275),(590,274),(615,285),(628,290),(640,322),(672,325),(700,345),(735,360),(800,345),(835,358),(842,400),(850,372),(880,352),(905,322),(932,372),(945,330),(985,285),(1005,262),(1040,228),(1060,222),(1075,200),(1090,190),(1112,196),(1112,560),(423,560)]
land0=poly(RID); C=bl(cv2.morphologyEx(np.clip(L,0,255).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(45,45))),6)
dk=np.clip((C*.80-L)/(C*.24),0,1)
TA=poly([(832,408),(832,300),(850,250),(885,238),(948,240),(945,300),(905,345),(862,372),(850,408)],1.5); TB=poly([(918,385),(912,250),(935,190),(985,142),(1090,146),(1085,190),(1062,222),(1040,232),(1005,262),(985,292),(958,330),(936,385)],1.5)
def tree(T,trunk):
    a=np.clip(bl(dk,.5)*1.15-.05,0,1); t=bl(poly(trunk),.5); return np.maximum(a,t)*T
aA=tree(TA,[(838,400),(840,370),(847,340),(858,308),(865,309),(854,342),(847,372),(846,400)]); aB=tree(TB,[(916,378),(921,350),(927,320),(936,283),(950,248),(964,217),(973,219),(958,252),(945,285),(936,322),(930,350),(927,378)])
rem=(np.maximum(cv2.dilate(aA,np.ones((5,5))),cv2.dilate(aB,np.ones((5,5))))>.10).astype(np.uint8); PL=cv2.inpaint(Vd.clip(0,255).astype(np.uint8),rem,5,cv2.INPAINT_TELEA).astype(np.float32); g_=Vd-bl(Vd,5); rm=bl(rem,1.2)[...,None]; PL=PL*(1-rm)+(cv2.GaussianBlur(PL,(0,0),5)+np.roll(g_,150,0)*(py<395)[...,None]*.9)*rm
# land mask: hand outline sharpened by the painting itself
edge=np.clip((bl(land0,7)-.5)*1.2+.5+(dk-.5)*.9*(np.abs(bl(land0,9)-.5)<.46),0,1); LAND=np.clip(np.where(bl(land0,6)>.985,1,np.where(bl(land0,6)<.02,0,edge)),0,1); LAND=bl(LAND,.7)[...,None]
skh=cv2.dilate((LAND[...,0]>.05).astype(np.uint8),np.ones((7,7))); skh[int(370-DY0):]=1; SKY=cv2.inpaint(cv2.resize(PL,(VW//4,VH//4),interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8),(cv2.resize(skh.astype(np.float32),(VW//4,VH//4),interpolation=cv2.INTER_AREA)>0).astype(np.uint8),4,cv2.INPAINT_TELEA); SKY=cv2.resize(SKY,(VW,VH),interpolation=cv2.INTER_CUBIC).astype(np.float32); w=bl(skh,3)[...,None]; SKY=PL*(1-w)+SKY*w
# mist: bright, soft, low in the valley
sat=PL.mean(2); MIST=np.clip((bl(sat,3)-50)/32,0,1)*sm(300,360,py)*LAND[...,0]; MIST=bl(MIST,3); FAR=np.clip((bl(sat,9)-34)/40,0,1)
SZ=512
def tile(sx,sy,k): z=np.random.default_rng(k).normal(0,1,(SZ,SZ)); f=np.exp(-2*(np.pi**2)*((np.fft.fftfreq(SZ)[None]*sx)**2+(np.fft.fftfreq(SZ)[:,None]*sy)**2)); z=np.fft.ifft2(np.fft.fft2(z)*f).real; return (z/z.std()).astype(np.float32)
N1=np.pad(.7*tile(44,20,1)+.45*tile(18,9,2)+.25*tile(7,4,3),((0,1),(0,1)),mode="wrap"); N2=np.pad(.75*tile(34,17,4)+.5*tile(13,7,5),((0,1),(0,1)),mode="wrap")
tx=lambda N,u,v:cv2.remap(N,np.mod(u,SZ).astype(np.float32),np.mod(v,SZ).astype(np.float32),cv2.INTER_LINEAR)
VAL=np.clip(1-np.abs(px-(650+(py-420)*-.15))/210,0,1)*sm(330,430,py)+.7*np.clip((px-930)/120,0,1)*sm(440,520,py); VAL=bl(np.clip(VAL,0,1),14)
# ---- time
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
ST=lambda t:float(sm(1.1,4.6,t)*(1-sm(8.2,11.3,t)))            # the storm
RN=lambda t:float(sm(2.3,4.9,t)*(1-sm(7.9,10.2,t)))
g_t=np.linspace(0,DUR,1201); sp=.45+1.9*np.array([ST(x) for x in g_t]); FL=np.r_[0,np.cumsum((sp[1:]+sp[:-1])/2)*(g_t[1]-g_t[0])]; TOT=FL[-1]; flow=lambda t:float(np.interp(t,g_t,FL)/TOT)      # 0..1 over the loop, faster in the storm
def flash(t):
    f=0
    for h,p,d in [(5.50,.75,.07),(5.70,1.,.26),(7.45,.5,.30)]:
        a=t-h
        if a>=-.034: f+=p*min(1,(a+.034)/.034)*math.exp(-max(a,0)/d)
    return f
gust=lambda t,p=0.:math.sin(TAU*3*t/DUR+p)*.55+math.sin(TAU*7*t/DUR+1.3+p*1.7)*.30+math.sin(TAU*13*t/DUR+.4+p*2.3)*.18
def two(im,u,n,vx,vy,W):      # paint that drifts on without ever jumping
    out=0
    for k in (0,.5):
        ph=(u*n+k)%1; out=out+cv2.remap(im,xx-(ph-.5)*vx*W,yy-(ph-.5)*vy*W,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)*(.5-.5*math.cos(TAU*ph))
    return out
def pine(col,a,bx,by,h,lean,t,w,p):      # bends from its foot; needles stream out and tremble
    s=np.clip((by-py)/h,0,1.15); tr=bx+lean*s; off=px-tr; dx=-(1-w)*(.115*h*s**1.5)-(1-w)*.10*np.clip(off,0,99)*np.clip(s*2,0,1)+w*(h*.030*s**1.6*(gust(t,p)+.25))+.35*(1-w)*s*math.sin(TAU*2*t/DUR+p)
    fl=np.clip(np.abs(off)/38,0,1)*np.clip(s*2,0,1); tt=TAU*t/DUR; tr_=fl*(.25+1.9*w)*(np.sin(23*tt-off/7+py/11)*.55+np.sin(37*tt-off/4.3+py/6+p)*.45); dy=(1-w)*fl*2.2*np.sign(off)*.8+tr_*.7
    mx,my=(xx-dx-tr_*.5).astype(np.float32),(yy-dy).astype(np.float32); A=cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); Cc=cv2.remap(col*a[...,None],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); return Cc,A[...,None]
SM=[(446,450,34,72,2.4),(492,450,40,62,2.4),(532,480,26,40,1.8),(572,505,32,44,2.),(778,470,28,46,2.),(812,420,28,42,1.8),(1060,560,44,70,2.),(700,435,34,40,1.4),(1090,250,32,70,2.2),(1040,270,40,60,1.6)]; SW_=sum(a*np.exp(-((px-c)/w_)**4)*np.clip((b-py)/h,0,1)**1.4*(py>b-h*1.25) for c,b,w_,h,a in SM); SW_=bl(SW_,2)
FOL=np.clip((70-sat)/30,0,1)*sm(280,340,py)*np.clip((px-820)/60,0,1)*(1-MIST)
# ---- rain, falling with the wind
r=np.random.default_rng(14); SL=.40
RA=[dict(n=n,ph=r.random(n),cy=r.integers(c0,c1,n),u=r.random(n)**.8,ln=r.uniform(l0,l1,n),br=r.uniform(.5,1,n),th=th) for n,c0,c1,l0,l1,th in ((900,15,20,10,18,1),(480,21,27,20,34,1),(150,29,36,34,58,1))]
hx=lambda i,c,k:np.modf(np.sin(i*12.9898+c*78.233+k*37.719)*43758.5453)[0]%1
S2=2; RW,RH=int(VW*K*S2),int(VH*K*S2)
def rain(t,I):
    lay=[]
    for q,d in enumerate(RA):
        m=np.zeros((RH,RW),np.uint8); c=d["cy"]*t/DUR+d["ph"]; ci=np.floor(c)%d["cy"]; f=c%1; on=np.where(d["u"]<I*1.02)[0]; X=hx(np.arange(d["n"]),ci,q)*(VW+320)-260; H=VH+80; Y=f*H-60; sc=K*S2
        for i in on: a=(X[i]+SL*Y[i],Y[i]); b=(a[0]-SL*d["ln"][i],a[1]-d["ln"][i]); cv2.line(m,(int(b[0]*sc*16),int(b[1]*sc*16)),(int(a[0]*sc*16),int(a[1]*sc*16)),int(255*d["br"][i]),d["th"],cv2.LINE_AA,4)
        lay.append(cv2.resize(m,(VW,VH),interpolation=cv2.INTER_AREA).astype(np.float32)/255)
    return .20*lay[0]+.30*lay[1]+.42*lay[2]
NS=70; SPX,SPY,SPC=r.uniform(430,1106,NS),r.uniform(558,566,NS),r.integers(14,26,NS); SPP=r.random(NS)
# ---- the hall: never moves; only light touches it
YY,XX=np.mgrid[0:1024,0:1536].astype(np.float32); FLR=np.exp(-((XX-768)/330)**4)*sm(604,612,YY)*(1-.7*sm(640,900,YY)); JAMB=(np.exp(-((XX-423)/26)**2)*(XX<424)+np.exp(-((XX-1112)/26)**2)*(XX>1111))*(YY<607); SILL=((YY>556)&(YY<610)&(XX>412)&(XX<1124)).astype(np.float32); PIL=np.exp(-((XX-262)/16)**2)*(XX<278)*(YY<640)+np.exp(-((XX-1278)/16)**2)*(XX>1262)*(YY<640); TAB=np.exp(-((XX-768)/430)**4)*sm(786,794,YY)*(1-sm(868,882,YY))
sw=np.zeros((1024,1536),np.uint8)
for q in ([(356,653),(1000,651),(1000,686),(356,687)],[(976,636),(991,636),(991,700),(976,700)],[(1000,653),(1130,653),(1130,684),(1000,684)]): cv2.fillPoly(sw,[np.array(q,np.int32)],1)
cv2.circle(sw,(1143,668),15,1,-1); SWD=bl(sw,.8); TOP=SWD*(np.exp(-((YY-656)/3.6)**2)+.35*np.exp(-((YY-664)/5)**2)); FLR=FLR*(1-SWD); lum=raw.mean(2)
crop=lambda a:cv2.resize(a[CY:CY+CH,CX:CX+CW],(PW,PH),interpolation=cv2.INTER_AREA)
def frame(t):
    t=t%DUR; S=ST(t); R=RN(t); F=flash(t); u=flow(t); w=S
    # sky
    sk=two(SKY,u,2,34,1.5,np.clip((400-py)/150,.15,1)); lowk=np.clip((py-84)/300,0,1)[...,None]; calm=sk*.72+(np.array((92,98,102))*(1-lowk)+np.array((132,130,120))*lowk)*.42; sky=calm*(1-S)+sk*np.array((.80,.83,.88))*S
    c1=np.exp(-((px-700)/190)**2-((py-190)/95)**2); c2=np.exp(-((px-990)/170)**2-((py-130)/80)**2); fg=(c1 if t<7 else c2)+.28; sky=sky*(1+1.7*F*fg[...,None])+np.array((44,50,64))*(F*fg)[...,None]
    # land, small trees, bushes
    d=SW_*(.12*math.sin(TAU*2*t/DUR)+w*(gust(t,.8)+.5)*.9)-SW_*(1-w)*.9; tt=TAU*t/DUR; d=d+FOL*w*(.9*np.sin(19*tt-px/9+py/13)+.6*np.sin(31*tt-px/5+py/7)); ld=cv2.remap(PL,xx-d.astype(np.float32),yy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
    mv=two(PL,u,3,46,-7,1.); mm=np.clip(MIST*1.25-.1,0,1)[...,None]; ld=ld*(1-mm)+mv*mm
    tone=lambda a:a*(np.array((1.14,1.12,1.04))*(1-S)+np.array((.82,.85,.90))*S)*(1+.75*F)
    ld=tone(ld)+np.array((9,9,7))*(1-S); img=sky*(1-LAND)+ld*LAND
    n=.6*tx(N1,px-u*2*SZ,py+20*math.sin(tt))+.5*tx(N2,px*1.3-u*3*SZ,py*1.2); ma=np.clip(.30+.42*n,0,1)*VAL*(.62-.12*S); vc=np.array((112,120,126))*(1-S)+np.array((86,96,108))*S+np.array((60,66,80))*F*.8; img=img*(1-ma[...,None])+vc*ma[...,None]
    # rain veil over the distance
    ve=(np.clip(.5+.28*tx(N2,px*.9-u*4*SZ,py*.35),0,1)*(.12+.34*FAR)*R)[...,None]; img=img*(1-ve)+(np.array((82,92,104))+np.array((60,64,74))*F)*ve
    for col,a,bx,by,h,le,p in ((Vd,aB,926,382,238,62,0.),(Vd,aA,841,404,164,34,1.1)): c,A=pine(col,a,bx,by,h,le,t,w,p); img=img*(1-A)+tone(c)
    if R>.003: rn=rain(t,R)[...,None]; img=img*(1-rn)+(np.array((158,172,188))*(1+.5*F))*rn
    # hall
    amb=1.07-.17*S; out=raw*amb; k=.10*(1-S)+F*np.array(1.); out=out+raw*((FLR*(.22*(1-S)+.95*F)+JAMB*(.2*(1-S)+1.2*F)+SILL*(.18*(1-S)+1.0*F)+PIL*.8*F+TAB*.45*F+.12*F)[...,None])*np.array((.92,1.,1.16))
    gl=0
    for h,p in ((5.68,1.),(7.45,.5)):
        a=t-h
        if -.03<a<1.1: x=340+860*float(np.clip(a/.62,0,1))**.9; gl=gl+p*(np.exp(-((XX-x)/70)**2)*1.0+.22*math.exp(-max(a,0)/.3))*float(np.clip((a+.03)/.06,0,1))*(1-float(sm(.55,1.0,a)))
    if np.ndim(gl): gg=(TOP*gl)[...,None]; out=out+(raw*1.7+np.array((74,86,108))*np.clip(lum/70,.25,1.2)[...,None])*gg
    dr=DOOR[...,None]; reg=out[DY0:DY1,DX0:DX1]; reg[:]=reg*(1-dr)+img*dr
    if R>.02:
        for i in range(NS):
            if SPP[i]>R: continue
            c=SPC[i]*t/DUR+SPP[i]; f=c%1; j=int(c)%SPC[i]; X=SPX[i]+(hx(i,j,9)-.5)*60; X=min(max(X,428),1108); a=(1-f)**1.5*.5*R; 
            for q in (-1,1,.2): qx,qy=X+q*7*f+3*f,SPY[i]-9*f*(1-f)*2.6*(.6+.4*abs(q)); ix,iy=int(qx),int(qy); out[iy:iy+2,ix:ix+2]+=np.array((90,100,112))*a
    o=P.copy(); v=crop(out); v=np.where(v>190,190+(1-np.exp(-(v-190)/45))*50,v); o[Y0:Y0+PH,X0:X0+PW]=np.interp(np.clip(v,0,255),np.arange(0,2561)/2560.*255,GAM).round().astype(np.uint8); return o
if MODE=="p":
    import time; a0=time.time(); check(frame,[0,4,7]); print("sec",round((time.time()-a0)/4,2)); c=lambda x:frame(x)[Y0:Y0+PH,X0:X0+PW]; Tm=[0,2.4,3.6,5.0,5.72,6.0,6.8,9.2,10.6]; F_=[c(x) for x in Tm]; Image.fromarray(np.vstack([np.hstack([cv2.resize(f,(620,414),interpolation=cv2.INTER_AREA) for f in F_[i:i+3]]) for i in (0,3,6)])).save("z.png"); Image.fromarray(np.vstack([np.hstack([cv2.resize(F_[j][0:350,228:742],None,fx=1.8,fy=1.8,interpolation=cv2.INTER_CUBIC) for j in g]) for g in ((0,1),(3,4))])).save("e.png")
if MODE=="s":
    z=lambda a:cv2.resize(a[80:330,400:640],None,fx=2.6,fy=2.6,interpolation=cv2.INTER_CUBIC); Image.fromarray(np.vstack([np.hstack([z(np.clip(PL*1.5,0,255)).clip(0,255),z(np.dstack([aB+aA]*3)*255).clip(0,255)]),np.hstack([z(np.clip(Vd*1.5,0,255)).clip(0,255),z(np.clip(SKY*1.5,0,255)).clip(0,255)])]).astype(np.uint8)).save("e.png")
if MODE=="r": run(frame,"sword.wav",OUT+".mp4",crf=6)

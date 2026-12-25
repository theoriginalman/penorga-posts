import sys; sys.path[:0]=["../toolkit"]
from base import *
import book_page
OUT="Penorga_Useful_For_Power"; CROP=(36,14,1536,1014); PW,PH=952,635; S=PW/1500.
book_page.still("statue_raw.png",CROP,["Religions are true for ordinary people,","false for intellectuals,","and useful for those in power."],None,OUT+".png",.85,y=248)
page=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); A=np.asarray(Image.open("statue_raw.png").convert("RGB").crop(CROP).resize((PW,PH),Image.LANCZOS),np.float32); LUTG=np.array([255*(i/255)**.85 for i in range(256)],np.float32)
yy,xx=np.mgrid[0:PH,0:PW].astype(np.float32); rng=np.random.default_rng(9); ox=lambda x:(np.asarray(x,np.float32)-36)*S; oy=lambda y:(np.asarray(y,np.float32)-14)*S
lum=A@np.array((.3,.59,.11),np.float32)
# ---- the broken edge, row by row
YL=[238,262,290,310,345,370,400,440,480,520,560,600,640,680,720,760,800]; XL=[978,960,948,935,930,922,918,919,918,925,932,945,958,968,972,970,973]; XR=[986,1012,1022,1035,1040,1053,1055,1050,1040,1035,1030,1015,1002,988,985,978,975]
R=np.arange(PH); y0,y1=int(oy(238)),int(oy(800)); eL=np.interp(R,oy(YL),ox(XL)); eR=np.interp(R,oy(YL),ox(XR)); sl=cv2.GaussianBlur(lum,(0,0),1.); 
for y in range(y0+4,int(oy(690))):
    for e,sg in ((eL,-1),(eR,1)):
        c=int(round(e[y])); k=np.arange(-7,8); g=(sl[y,c+k+1]-sl[y,c+k-1])*sg-np.abs(k)*.5; e[y]=c+k[np.argmax(g)]
fl=lambda e,n:np.array([np.median(np.pad(e,n,"edge")[i:i+2*n+1]) for i in range(PH)])
eL,eR=[cv2.GaussianBlur(fl(e,2).astype(np.float32)[None],(0,0),.8)[0] for e in (eL,eR)]
mid=cv2.GaussianBlur(((eL+eR)/2)[None].astype(np.float32),(0,0),7)[0]; crack=mid+np.interp(R,np.linspace(0,PH,90),rng.normal(0,2.6,90)); on=((R>=y0)&(R<=y1)).astype(np.float32); hL=np.maximum(crack-eL,.4)*on; hR=np.maximum(eR-crack,.4)*on
bl=lambda e:cv2.GaussianBlur(e[None].astype(np.float32),(0,0),16,borderType=cv2.BORDER_REPLICATE)[0]
sL=np.maximum(bl(np.where(on>0,hL,0)),0); sR=np.maximum(bl(np.where(on>0,hR,0)),0)      # the slow shape of the gap, so folds further out move evenly
# ---- inside: empty dark, and the crown as light on top of it
hole=((xx>eL[:,None]+1)&(xx<eR[:,None]-1)&(on[:,None]>0)); bx=(slice(int(oy(236)),int(oy(500))),slice(int(ox(905)),int(ox(1068)))); dk=np.array((13,10,9),np.float32); INN=np.empty_like(A); nz=cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),2.2); nz/=nz.std(); INN[:]=dk; INN+=(nz*1.5)[...,None]
gc=np.exp(-(((xx-ox(986))/30)**2+((yy-oy(452))/34)**2)); INN+=(gc*13)[...,None]*np.array((1.25,.78,.35),np.float32)
hm=cv2.GaussianBlur(cv2.erode(hole.astype(np.uint8),np.ones((5,5),np.uint8)).astype(np.float32),(0,0),1.); CRN=np.clip(A-dk*1.6,0,255)*hm[...,None]; q=np.zeros((PH,PW),np.float32); q[int(oy(384)):int(oy(486)),int(ox(934)):int(ox(1038))]=1; q[int(oy(236)):int(oy(392)),int(ox(970)):int(ox(1001))]=1; CRN*=cv2.GaussianBlur(q,(0,0),1.2)[...,None]
PV=(float(ox(985)),float(oy(232)))
# ---- flames
hot=((A[...,0]>225)&(A[...,1]>150)&(yy>oy(820))).astype(np.uint8); hot=cv2.morphologyEx(hot,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); n,_,st,cn=cv2.connectedComponentsWithStats(hot); FL=[(cn[i][0],st[i][1]+st[i][3],max(4,st[i][3]),max(2,st[i][2]),rng.uniform(0,TAU),int(rng.integers(5,10)),int(rng.integers(11,19))) for i in range(1,n) if 3<=st[i][4]<220 and st[i][3]<34 and st[i][2]<16]
low=np.clip((yy-oy(470))/(PH-oy(470)),0,1)**1.3
def flick(t): p=TAU*t/DUR; return .5*math.sin(7*p+.4)+.3*math.sin(12*p+2.1)+.2*math.sin(19*p+4)
def draught(t): p=TAU*t/DUR; return .75+.35*math.sin(3*p)+.25*math.sin(8*p+1)          # always leans the same way
# ---- how far the chest has opened, for every row
def opened(t):
    tip=oy(238)+(oy(800)-oy(238))*float(sm(1.5,3.0,t)); hair=np.clip((tip-R)/14,0,1); d=np.abs(R-oy(410))/(oy(800)-oy(410)); u=np.clip((t-2.9-.7*d)/2.7,0,1); o=u*u*(3-2*u); v=np.clip((t-8.9-.35*(1-np.clip(d,0,1)))/2.2,0,1); c=1-v*v*(3-2*v); h2=1-float(sm(10.9,11.5,t)); return (np.maximum(.93*o*c,0)+.07*hair*np.maximum(c,h2*.55)).astype(np.float32)
CH=[]
for i in range(26):
    y=rng.uniform(oy(290),oy(620)); sd=rng.choice((-1,1)); t0=rng.uniform(1.9,4.6); CH.append((t0,y,sd,rng.uniform(4,16)*sd,rng.uniform(1.3,3.1),rng.uniform(0,TAU),rng.uniform(-7,7),rng.uniform(.65,1.05)))
def crownang(t): return math.radians(4.6)*pulse(t,2.6,4.0,8.6,11.0)*math.sin(TAU*(t-3.0)/2.4)
def frame(t):
    t=t%DUR; o=opened(t); fk=flick(t)
    # the stone, drawn together until the two edges meet
    c=crack[:,None]; d=xx-c; ad=np.abs(d); h=np.where(d>0,hR[:,None],hL[:,None]); oo=o[:,None]; D=h+95+0*d; e=oo*h; skip=9*(1-np.clip(oo*2.2,0,1))*np.clip(h/14,0,1); hs=np.where(d>0,sR[:,None],sL[:,None]); fall=np.clip(1-(ad-e)/np.maximum(D-e,1),0,1); fall=fall*fall*(3-2*fall)*.35+fall*.65; b=sm(2,20,ad-e); sr=ad+((h+skip-e)*(1-b)+(hs+skip-oo*hs)*b)*fall; act=on[:,None]; mx=np.where(act>0,c+np.sign(d)*sr,xx).astype(np.float32); ST=cv2.remap(A,mx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    cl=1-np.clip(oo*3.5,0,1); w=.5*np.clip(1-ad/13,0,1)*cl*act
    if w.max()>0:
        hh=np.where(d>0,hL[:,None],hR[:,None]); s2=hh+9*np.clip(hh/14,0,1)+ad; OT=cv2.remap(A,(c-np.sign(d)*s2).astype(np.float32),yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); ST=ST*(1-w[...,None])+OT*w[...,None]
    ins=np.clip(e-ad+.5,0,1)*act; ins*=np.clip(e/.35,0,1)
    F=ST
    if ins.max()>0:
        a=crownang(t); M=cv2.getRotationMatrix2D(PV,math.degrees(a),1); K=cv2.warpAffine(CRN,M,(PW,PH),flags=cv2.INTER_LINEAR); I=INN+K*(1+.10*fk); ed=np.exp(-np.clip(e-ad,0,99)/3.5)*.55; I=I*(1-ed)[...,None]; F=ST*(1-ins[...,None])+I*ins[...,None]
    # chips of stone shaken loose
    for t0,y,sd,vx,r,ph,w0,k in CH:
        u=t-t0
        if 0<u<2.2:
            Y=y+230*u*u; row=int(min(PH-1,y)); X=crack[row]+sd*o[row]*(hR if sd>0 else hL)[row]+vx*u
            if Y>oy(882): continue
            z=ph+w0*u; pt=np.array([(X+r*m*math.cos(z+g),Y+r*m*math.sin(z+g)) for g,m in ((0,1),(1.5,.75),(2.9,1.05),(4.4,.7))]); al=min(1,u*9); col=np.array((118,106,88))*k*(1+.5*float(np.clip((Y-oy(500))/200,0,1)))
            x0,y0_=int(X)-6,int(Y)-6; m=np.zeros((13,13),np.uint8); cv2.fillConvexPoly(m,np.round((pt-(x0,y0_))*16).astype(np.int32),255,cv2.LINE_AA,4); m=(m/255.*al)[...,None]; s_=(slice(y0_,y0_+13),slice(x0,x0+13)); F[s_]=F[s_]*(1-m)+col*m
    # the flames bend and stretch; the light on the stone breathes with them
    F*=(1+.055*fk*low)[...,None]; ux=np.zeros((PH,PW),np.float32); uy=np.zeros((PH,PW),np.float32); p=TAU*t/DUR; dr=draught(t)
    for x,y,hf,wf,ph,f1,f2 in FL:
        g=hf*1.5; a,b=max(0,int(x-g-6)),min(PW,int(x+g+7)); q0,q1=max(0,int(y-hf*2.1)),min(PH,int(y+3)); X=xx[q0:q1,a:b]-x; Y=y-yy[q0:q1,a:b]; k=np.exp(-(X/(wf*.9+2.5))**2)*np.clip(Y/hf,0,1.4)*np.clip((2.0-Y/hf)/.7,0,1); sw=dr*.17*hf+.10*hf*math.sin(f1*p+ph); ux[q0:q1,a:b]+=k*sw; uy[q0:q1,a:b]+=k*hf*(.15*math.sin(f2*p+ph)+.08*math.sin(f1*p+2*ph))
    y_=int(oy(800)); F[y_:]=cv2.remap(F,(xx-ux)[y_:].astype(np.float32),(yy+uy)[y_:].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    O=page.copy(); O[548:548+PH,64:64+PW]=np.interp(np.clip(F,0,255),np.arange(256),LUTG).astype(np.uint8); return O
if __name__=="__main__":
    if sys.argv[1]=="p":
        print("flames",len(FL)); check(frame,[0,3.4,6.5]); T=[0,2.3,3.2,4.0,4.8,6.4,8.6,10.0,11.3]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[548:1183,360:1010],(560,547),interpolation=cv2.INTER_AREA) for x in T[i:i+3]]) for i in range(0,9,3)])).save("z.png")
        Image.fromarray(np.hstack([cv2.resize(frame(x)[640:1080,520:820],(600,880),interpolation=cv2.INTER_CUBIC) for x in (0,3.2,6.6)])).save("e.png")
    else: run(frame,"statue.wav",OUT+".mp4")

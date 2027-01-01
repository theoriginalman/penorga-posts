"""Penorga: "You're not broken. You're a boat waiting for the tide."   Framed oil painting.
A boat lies on its side on an empty tidal flat. The sea comes in along the channels, lifts it upright, lets it float, and goes out again.
The flat and the boat are two real paintings. Every painted pixel of sand gets a height, so the water finds its own way.
python tide.py p T T T T T T   |   python tide.py f T   |   tide_render.py exports"""
import os,sys
sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
import book_page
X0,Y0,FW,FH=64,548,952,635; CROP=(70,92,1450,1012); OUT="Penorga_Waiting_For_The_Tide"; HOR=408.
if not os.path.exists("page.png"): book_page.still("flat.png",CROP,["You’re not broken.","You’re a boat waiting for the tide."],None,"page.png",1.,278)
PAGE=np.asarray(Image.open("page.png").convert("RGB")).copy()
ROOM=np.asarray(Image.open("flat.png").convert("RGB"),np.float32); RH,RW=ROOM.shape[:2]
bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s)
yy,xx=np.mgrid[0:RH,0:RW].astype(np.float32); rng=np.random.default_rng(4)
rm=lambda a,x,y,b=cv2.BORDER_REFLECT:cv2.remap(a.astype(np.float32),x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR,borderMode=b)
# ---- the boat
BX,BY,BS=655.,862.,.49; EYE=1.75; PPM=(BY-HOR)/EYE; FOC=1500.; HB=.10; HEEL=-31.; KX,KY=513.,938.
def boat():
    b=np.asarray(Image.open("boat.png").convert("RGB"),np.float32); c=cutout(b,(90,930,70,980),16); al=c[...,3]/255; rgb=c[...,:3]
    # take the cream light off the edge
    core=(al>.97).astype(np.uint8); core=cv2.erode(core,np.ones((3,3))); w=bl(core,3)[...,None]; fill=bl(rgb*core[...,None],3)/np.maximum(w,1e-3); rgb=np.where(core[...,None]>0,rgb,np.where(w>.02,fill,rgb))
    return rgb,al
BRGB,BA=boat(); BOX,BOY=90,70
def put(th,x,y):
    """boat turned th degrees about the foot of its stem, which stands at x,y"""
    M=cv2.getRotationMatrix2D((KX-BOX,KY-BOY),-th,BS); M[:,2]+=(x-(KX-BOX),y-(KY-BOY)); w=lambda a:cv2.warpAffine(a,M,(RW,RH),flags=cv2.INTER_LINEAR)
    a=w(bl(BA,.75)); c=w(bl(BRGB*BA[...,None],.75))/np.maximum(a,.02)[...,None]; return np.minimum(c,255),a
# ---- how high each bit of painted sand stands, in metres
def smooth(sx,sy,seed):
    n=np.random.default_rng(seed).normal(size=(RH,RW)).astype(np.float32); n=cv2.GaussianBlur(n,(0,0),sigmaX=sx,sigmaY=sy); return n/n.std()
CH=[[(0,517),(140,520),(330,500),(480,490),(560,478),(615,485),(520,494),(330,508),(215,528),(345,562),(410,566),(330,596),(255,620),(300,660),(470,690),(620,706),(700,728),(560,716),(400,692),(250,668),(0,665),(0,612),(140,606),(250,596),(340,574),(200,538),(140,522),(0,520)],
    [(1400,505),(1290,524),(1330,546),(1170,580),(1100,606),(930,650),(872,704),(960,742),(1005,770),(990,800),(1100,850),(1250,930),(1330,1024),(1536,1024),(1536,905),(1400,868),(1250,800),(1120,745),(1030,700),(1060,655),(1180,606),(1290,570),(1360,548),(1300,524),(1400,512)]]
cm=np.zeros((RH,RW),np.float32)
for p in CH: cv2.fillPoly(cm,[np.array(p,np.int32)],1.,cv2.LINE_AA)
pers=np.clip((yy-HOR)/454,.03,2)
def chan():
    "distance from the nearest channel, measured on the ground"
    d=cv2.distanceTransform((cm<.5).astype(np.uint8),cv2.DIST_L2,5)/ (PPM*pers); return d
DC=chan(); CMS=np.minimum(1,bl(cm,7)*1.25); g=ROOM.mean(2); fine=(bl(g,1.6)-bl(g,14))/22
HT=.02+.20*sm(425,1000,yy)+.045*(smooth(190,42,1)*.6+smooth(70,17,2)*.4)*sm(430,560,yy)+.16*(1-np.exp(-DC/.55))-.115
HT+=.034*np.clip(fine,-1.2,1.2)*sm(470,640,yy)*(1-cm)
# the flat where the boat lies is firm and a little hollow round the keel
HT+=(.011*smooth(26,3.2,6)+.007*smooth(9,1.5,7))*sm(428,470,yy)*(1-.5*sm(600,900,yy))*(1-cm)
near=np.exp(-((xx-BX)/270)**2-((yy-BY+18)/85)**2); HT=HT*(1-near)+(HB+.022*np.clip(fine,-1,1)-.03*np.exp(-((xx-BX)/90)**2-((yy-BY)/22)**2))*near
HT=np.where(cm>.5,np.minimum(HT,.004),np.maximum(HT,.012)); HT=bl(HT,.8); HT=np.where(yy<430,-.02,HT)
SAND0=BY-24-.30*np.clip(BX-xx,0,400)+.10*np.clip(xx-BX,0,400)+3*np.sin(xx/37.); ROUGH=2.6*np.sin(xx/17.)+1.6*np.sin(xx/6.1+1)+bl(fine,1)*6; SAND=SAND0+ROUGH
# ---- timing
LM=.65
from scipy.interpolate import PchipInterpolator
LV=PchipInterpolator([0,.45,1.3,2.3,3.3,4.4,5.5,6.4,7.3,8.4,9.45,10.4,11.25,11.75,12],[0,0,.035,.085,.175,.38,.59,.65,.65,.53,.30,.125,.035,0,0])
def level(t): return float(LV(t%DUR))
DRAFT=.415
def heel(t):
    L=level(t)-HB; a=HEEL*(1-float(sm(.10,.43,L))); e=float(sm(.36,.56,L)); tt=TAU*t/DUR
    return a+e*(2.1*math.sin(5*tt+.5)+1.1*math.sin(8*tt+2.)), max(0.,L-DRAFT)*1.+.012*e*math.sin(6*tt+1)
# ---- small waves on the flood; every period divides 12 s. They come from the sea towards us, a little to the right.
WV=[]
for n,amp,ds in [(7,.0060,(8,)),(9,.0055,(24,-14)),(12,.0050,(12,38)),(15,.0042,(-20,18)),(19,.0034,(30,2)),(24,.0026,(-8,45)),(30,.0018,(15,-28)),(38,.0012,(5,40))]:
    w=TAU*n/DUR; k=w*w/9.81
    for d in ds: d=math.radians(d); WV.append((-k*math.sin(d),k*math.cos(d),w,amp/len(ds)**.5,rng.uniform(0,TAU),k))
# sky, drifting slowly to the right behind a fixed horizon
SKY=ROOM[:409].copy(); HEAD=np.clip(poly_:=cv2.fillPoly(np.zeros((RH,RW),np.float32),[np.array([(1110,409),(1125,401),(1180,395),(1290,388),(1400,384),(1536,385),(1536,412),(1110,412)],np.int32)],1.,cv2.LINE_AA),0,1)
sy_,sx_=np.mgrid[0:409,0:RW].astype(np.float32); LOW=np.clip((409-sy_)/260,0,1)**.7
def sky(t):
    tt=TAU*t/DUR; acc=0
    for k in (0,.5):
        ph=(t/DUR+k)%1; acc=acc+cv2.remap(SKY,sx_-(ph-.5)*34*LOW,sy_,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)*(.5-.5*math.cos(TAU*ph))
    return acc
GLOW=(np.exp(-((xx-500)/430)**2-((yy-360)/85)**2))[...,None]
CANVAS=1+(g-bl(g,1.1))/255*.0
STROKE=np.clip((ROOM[560:1000].mean(2)*0+1),0,1)
def brush():
    "the horizontal brushwork of the painted channel, tiled, to lay over the new water"
    s=ROOM[40:360,20:1516].mean(2); d=bl(s,.7)-bl(s,7); d=np.block([[d,d[:,::-1]],[d[::-1],d[::-1,::-1]]]); return np.clip(d/d.std(),-2.5,2.5)
BR=brush()
def paint(t,dbg=False):
    t=t%DUR; tt=TAU*t/DUR; L=level(t); th,lift=heel(t); E=L/LM; warm=.30*E
    S=sky(t); base=ROOM.copy(); hm=HEAD[:409,:,None]; base[:409]=S*(1-hm)+base[:409]*hm
    k1=np.sin(7*tt+yy/2.6/np.sqrt(pers)+xx/60)+.7*np.sin(11*tt+yy/1.7/np.sqrt(pers)-xx/41)+.5*np.sin(16*tt+yy/1.2/np.sqrt(pers)+xx/23); k1=k1*CMS
    base=np.where(CMS[...,None]>.02,rm(base,xx+k1*1.9*pers,yy+k1*.5*pers),base)*(1+.035*k1)[...,None]
    sea=((yy>409)&(yy<427))*.055*np.sin(9*tt-xx/6.+2.6*np.sin(xx/31.+yy)+yy*2.1)*np.exp(-((xx-510)/330)**2); base=base*(1+sea)[...,None]
    base=base*(1+GLOW*warm*np.array((1.,.62,.22),np.float32)); SK=base[:409]
    # shadow the boat throws on the sand under it
    sh=.62*np.exp(-(((xx-BX+30)/150)**2+((yy-BY+22)/30)**2)**1.2)+.5*np.exp(-((xx-BX-8)/60)**2-((yy-BY+2)/13)**2); lean=np.clip(-th/31,0,1); d_=yy-SAND; sh=lean*(.80*np.exp(-np.clip(d_,0,None)/13)*np.exp(-np.abs((xx-BX+62)/98)**4)+.42*np.exp(-np.abs(d_-10)/34)*np.exp(-((xx-BX+55)/150)**2))*(d_>-60)+(1-lean)*.5*np.exp(-((xx-BX-8)/60)**2-((yy-BY+2)/13)**2)+.30*lean*np.exp(-((xx-BX-75)/80)**2-((yy-BY+34)/18)**2); low=base*(1-np.clip(sh,0,.86)*(1-.9*min(1,lift*9)))[...,None]
    # boat
    by=BY-lift*PPM; bx=BX+lift*PPM*.10; C,A=put(th,bx,by); cg=C.mean(2,keepdims=True); C=(cg+(C-cg)*.80)*.80*np.array((.90,.92,.96),np.float32)*(1+.10*E*np.array((1.1,.7,.3),np.float32))
    edge=np.clip((by-yy)/150,0,1); C=C*(.60+.40*edge)[...,None]
    fr=min(1.,lift*25); wet=float(sm(-.03,.03,L-HB)); line=SAND0+ROUGH*(1-wet)+5*wet+70*(1-lean); bury=np.clip((line-yy)/2.6,0,1); bury=1-(1-bury)*(1-fr); ao=np.exp(-np.clip(line-yy,0,None)/15.)*(1-fr)*.62*(1-.6*wet); C=C*(1-ao)[...,None]; A=A*bury
    low=low*(1-A[...,None])+C*A[...,None]
    if L<1e-4: return low
    # how deep the water is over each pixel; edges breathe with the small waves
    swash=.007*np.sin(5*tt+DC*3+xx/170)+.005*np.sin(9*tt-yy/26+xx/95); D=L-HT+swash*min(1,E*6)
    yw0=BY-(L-HB)*PPM; off=np.abs(xx-bx)/(365*BS); yw=yw0-44*BS*np.clip(off,0,1.3)**1.5; yw=lean*(SAND0-max(0.,L-HB)*PPM)+(1-lean)*yw; yw=yw+1.3*np.sin(xx/13.+5*tt)*min(1,E*3)
    Db=(yy-yw)/PPM; D=D*(1-A)+Db*A
    m=np.clip(D/(.004+.004*np.clip(pers,0,1)),0,1)*(yy>HOR+.5); 
    z=FOC*(EYE-(L-HB)*.9)/np.maximum(yy-HOR,1.2)/1.; X=(xx-768)/FOC*z
    calm=np.clip(D/.20,.12,1)*(.55+.45*E); gx=np.zeros_like(xx); gz=np.zeros_like(xx)
    foot=z*z/(FOC*EYE)
    for kx,kz,w,a,p,k in WV:
        f=np.clip(TAU/k/foot/3-.6,0,1); c=np.cos(kx*X-kz*z*-1*1.+w*t*1.+p)*a*f; gx+=c*kx; gz+=c*kz
    gx*=calm; gz*=calm
    dx=gx*520; dy=gz*760
    # the sky in the water
    u=yy-HOR; ry=HOR-14*sm(0,40,u)-26-330*(1-np.exp(-u/360))-np.clip(dy,-90,120)*(.35+.65*sm(0,140,u)); rx=xx+dx*.8
    ref=rm(SK,rx,np.clip(ry,1,405)); ref=ref*np.array((.91,.91,.92),np.float32)
    # the boat in the water
    q=1/(1+np.clip(yy-yw,0,400)/110); my=2*yw-yy+dy*.50*q; mx=xx+dx*.75*q; ra=rm(A,mx,my,cv2.BORDER_CONSTANT)*np.clip((yy-yw)/3,0,1)*np.clip((bx+235-xx)/20,0,1)*np.clip((xx-bx+235)/20,0,1)*np.clip(1-(my-yw)/8,0,1); rc=rm(C,mx,my)*np.array((.70,.76,.80),np.float32)
    ra=bl(ra,1.2)*(.92-.50*sm(60,300,yy-yw)); rc=bl(rc,1.2); ref=ref*(1-ra[...,None])+rc*ra[...,None]
    F=.50+.46*np.exp(-u/260); F=np.clip(F+gz*1.1,.30,.97); F=F*np.clip(.55+D/.10,0,1)
    T=np.exp(-np.maximum(D,0)*7.5); body=np.array((40,47,50),np.float32)*(1+.25*E)
    rl=rm(low,xx+dx*.12*T,yy+dy*.06*T)
    w_=(rl*(.80*T[...,None])+body*(1-T)[...,None])*(1-F)[...,None]+ref*F[...,None]
    # brushwork, and a thin bright lip where the water meets the sand
    b=rm(BR,(X*150+t/DUR*0+3000)%(BR.shape[1]-2),(z*95+2000)%(BR.shape[0]-2)); w_=w_*(1+.030*b*np.clip(u/120,0,1))[...,None]
    w_=w_*(1+np.clip(gz*2.2+gx*.5,-.22,.35))[...,None]
    lip=.8*np.exp(-((D-.005)/.005)**2)*(1-A)*np.clip((u-60)/160,0,1)*min(1,E*8); w_=w_+lip[...,None]*np.array((34,31,30),np.float32)
    ha=np.exp(-((yy-yw)/2.6)**2)*A; w_=w_*(1-.35*ha)[...,None]
    kp=(CMS*(1-sm(.03,.22,L))*.85)[...,None]; w_=w_*(1-kp)+rm(low,xx+dx*.10,yy+dy*.05)*kp
    far=(1-sm(428-9*min(1,L*5),446-22*min(1,L*5),yy))[...,None]; w_=w_*(1-far)+base*far
    return low*(1-m[...,None])+w_*m[...,None]
def frame(t):
    im=paint(t); c=im[CROP[1]:CROP[3],CROP[0]:CROP[2]]; f=cv2.resize(c,(FW,FH),interpolation=cv2.INTER_AREA); o=PAGE.copy(); o[Y0:Y0+FH,X0:X0+FW]=np.clip(f+.5,0,255).astype(np.uint8); return o
if __name__=="__main__" and sys.argv[1]=="p":
    import time; s=time.time(); T=[float(x) for x in sys.argv[2:]]; V=[frame(x)[Y0:Y0+FH,X0:X0+FW] for x in T]; print((time.time()-s)/len(T)); Image.fromarray(np.vstack([np.hstack(V[i:i+2]) for i in range(0,len(V)//2*2,2)])).save("p.png")
if __name__=="__main__" and sys.argv[1]=="f": Image.fromarray(frame(float(sys.argv[2]))).save("f.png")

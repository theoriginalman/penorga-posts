"""Penorga: "The sole cause of man's unhappiness is that he does not know how to stay quietly in his room." Blaise Pascal, Pensees.
Framed oil painting. A lamp, a warm empty chair and a cup still steaming; outside the window, the one who could not stay, in a storm.
python pascal.py p T T T"""
import os,sys
sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
import book_page,pascal_sea as sea
X0,Y0,FW,FH=64,548,952,635; CROP=(176,0,1496,880); SC=FW/1320.
OUT="Penorga_Stay_Quietly"
if not os.path.exists("page.png"): book_page.still("room.png",CROP,["The sole cause of man’s unhappiness","is that he does not know how","to stay quietly in his room."],"Blaise Pascal","page.png",1.,196)
PAGE=np.asarray(Image.open("page.png").convert("RGB")).copy()
ROOM=np.asarray(Image.open("room.png").convert("RGB"),np.float32); SHEET=np.asarray(Image.open("sheet.png").convert("RGB"),np.float32)
bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s)
# ---- the window, in painting pixels
WX,WY,WW,WH=816,86,538,540; RS=2; HZ=460-WY; CX=1085-WX
PANES=[[(823,96),(1072,94.5),(1072,248.7),(823,250)],[(1088,94),(1346,92.7),(1346,248),(1088,248.6)],[(823.3,266),(1072,264.3),(1072,616.3),(824.3,615.2)],[(1088,264.3),(1346,264),(1346,618),(1088,616.6)]]
def poly(pts,k=8):
    m=np.zeros((WH*k//2,WW*k//2),np.uint8); k=k//2; cv2.fillPoly(m,[np.round((np.array(pts)-(WX,WY)+.0)*k).astype(np.int32)],255); return cv2.resize(m,(WW,WH),interpolation=cv2.INTER_AREA).astype(np.float32)/255
GLASS=np.clip(sum(poly(p) for p in PANES),0,1)[...,None]
OLD=ROOM[WY:WY+WH,WX:WX+WW].copy()
# dark edge just inside each pane, as the frame shades the glass
EDGE=1-.35*(1-np.clip((bl(GLASS[...,0],3.)-.5)/.42,0,1))[...,None]
# ---- sky from the study sheet, graded to the painted room
sk=SHEET[8:500,8:1016]; sk=cv2.resize(sk,(int(1008*.93*RS),HZ*RS+60),interpolation=cv2.INTER_CUBIC); g=sk.mean(2,keepdims=True); sk=(g+(sk-g)*.95)*np.array((.60,.68,.74),np.float32); vv=np.linspace(0,1,sk.shape[0])[:,None,None]; SKY=(sk*(1.05-.16*np.clip((vv-.72)/.28,0,1))).astype(np.float32)
yw,xw=np.mgrid[0:WH*RS,0:WW*RS].astype(np.float32); LOW=np.clip(1-yw/(HZ*RS),0,1)
# ---- the ship
def ship():
    s=SHEET[1066:1412,280:752]; pap=np.median(SHEET[1040:1060,100:900].reshape(-1,3),0); loc=cv2.GaussianBlur(np.where((np.abs(s-pap).max(2)<14)[...,None],s,pap),(0,0),12); d=np.max(loc-s,2)
    a=np.clip((d-7)/40,0,1); body=cv2.morphologyEx((d>26).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3))); a=np.maximum(a,bl(body,.6)*(d>20)); c=np.clip((s-loc*(1-a[...,None]))/np.maximum(a[...,None],.12),0,255)
    for q in ([(369,1176),(422,1204),(433,1312),(326,1297)],[(521,1158),(585,1186),(612,1228),(626,1303),(512,1290)]):
        m=np.zeros(a.shape,np.uint8); cv2.fillPoly(m,[np.array(q)-(280,1066)],1); m=cv2.erode(m,np.ones((7,7))); a=np.maximum(a,bl(m,1.)); c=np.where(m[...,None]>0,s,c)
    lan=np.zeros(a.shape,np.float32); cv2.circle(lan,(305-280,1308-1066),16,1,-1); return c,a,lan
SC_,SA,LAN=ship(); SHW=168.; SK_=SHW/436.; HULLX,HULLY=478-280,1386-1066      # waterline point, a little above the keel
SHX=1212-WX; W_=sea.setup((SHX-CX)/sea.FOC*sea.ZS)
DET,LACE=sea.tex(SHEET)
def storm(t): return float(sm(.3,5.2,t)*(1-sm(7.6,11.9,t)))
def amp(t): return .56+.50*storm(t)
def flash(t): return float(1.25*math.exp(-max(0,t-6.72)/.16)*sm(6.58,6.72,t)+.8*math.exp(-max(0,t-7.02)/.42)*sm(6.92,7.02,t))*(t<11)
off=np.concatenate([np.linspace(.35,30,120),np.linspace(30.3,330,560)]); ZR=(sea.HE*sea.FOC/off).astype(np.float64); PXG=np.linspace(-150,WW+150,1150)
rng=np.random.default_rng(8); NR=420; RA=np.stack([rng.random(NR),rng.random(NR),rng.integers(15,24,NR),rng.random(NR)],1)
WAKE=None
def ride(t):
    """height and slope of the water under the ship, felt over its whole length"""
    A=amp(t); X=sea.XS; hs=[]
    for d in (-11,-7,-3,1,5,9):
        x,z=X+d,sea.ZS
        for _ in range(3):
            q=sea.disp(x,z,t,W_,A,9); x,z=X+d-q[0],sea.ZS-q[2]
        hs.append(q[1])
    hs=np.array(hs); s=np.polyfit(np.array((-11,-7,-3,1,5,9.)),hs,1)[0]; return hs.mean(),s
R_=None
def rides():
    """a heavy hull answers late and smoothly"""
    a=np.array([ride(i/30) for i in range(360)]); f=np.fft.rfftfreq(360,1/30); r=np.fft.rfft(a,axis=0); r=r*(1/(1+1j*f*1.6))[:,None]; return np.fft.irfft(r,360,axis=0)
def at(a,t):
    x=(t*30)%360; i=int(x); return a[i]*(1-(x-i))+a[(i+1)%360]*(x-i)
def pose(t):
    h,s=at(R_,t); tt=TAU*t/DUR; return HZ+sea.FOC*(sea.HE-h)/sea.ZS+7.5,-math.degrees(math.atan(s))*1.25+1.4*math.sin(3*tt+1)
SP=None
def spray(o,t):
    """water thrown up when the bow comes down hard, carried off by the same wind"""
    global SP
    if SP is None:
        r=np.random.default_rng(3); SP=[]
        bow=[pose(i/30)[0]+75*math.sin(math.radians(pose(i/30)[1])) for i in range(360)]; v=np.array([(bow[(i+2)%360]-bow[i-2])/4*30 for i in range(360)]); print("bow speed",v.max().round(),v.argmax()/30)
        for i in range(360):
            n=max(0,v[i]-22)*.95; n=int(n)+(r.random()<n%1)
            for _ in range(n): SP.append((i/30,shx(i/30)+66+r.normal(0,5),bow[i]-1,r.uniform(-14,34),-r.gamma(3.,13.),r.uniform(.5,1),r.uniform(.5,1.25)))
        print("drops",len(SP))
    m=np.zeros((WH*RS,WW*RS),np.float32); m8=np.zeros((WH*RS,WW*RS),np.uint8)
    for s,x,y,vx,vy,q,z in SP:
        a=(t-s)%DUR
        if a>1.5: continue
        X=x+vx*a+26*a*a*.5; Y=y+vy*a+62*a*a*.5; e=q*(1-a/1.5)*min(1,a/.05); cv2.circle(m8,(int(X*RS*8),int(Y*RS*8)),int(z*(1+a*1.6)*8),int(200*e),-1,cv2.LINE_AA,3); m=np.maximum(m,m8) if False else m
    m=np.maximum(bl(m8,1.)*.8,bl(m8,5.)*1.5)/255; return o*(1-.8*m[...,None])+np.array((176,186,186),np.float32)*.8*m[...,None]
def shx(t): tt=TAU*t/DUR; return SHX+7*math.sin(tt+.6)+3*math.sin(2*tt)
def outside(t):
    global R_
    if R_ is None: R_=rides()
    tt=TAU*t/DUR; E=storm(t); fl=flash(t); acc=0
    for k in (0,.5):
        ph=(t/DUR+k)%1; acc=acc+cv2.remap(SKY,xw+330-(ph-.5)*150*(.35+.65*LOW),yw,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)*(.5-.5*math.cos(TAU*ph))
    img=acc*(1-.26*E)
    if fl>.004:
        gl=np.exp(-((xw-WW*RS*.33)/300)**2-((yw-HZ*RS*.40)/250)**2); lum=acc.mean(2)/95; img=img+(fl*(gl*(30+95*np.clip(lum,0,1.6)**1.6)+16)*(yw<HZ*RS+8))[...,None]*np.array((.86,.95,1.08),np.float32)
    SKc=np.array([(92,101,108),(40,47,56)],np.float64)*(1-.24*E)*(1+.9*fl)
    g=np.zeros((ZR.size,PXG.size,7),np.float32); sea.grid(PXG,ZR,t,W_,amp(t),float(CX),float(HZ),RS,DET,LACE,g,SKc,E,sea.XS+(shx(t)-SHX)*sea.ZS/sea.FOC,.25+.75*E); g[...,0]+=PXG[0]*RS
    wat=np.zeros((WH*RS,WW*RS,3),np.float32); dep=np.full((WH*RS,WW*RS),1e9,np.float32); sea.raster(g[::1],wat,dep)
    m=(dep<1e8).astype(np.float32); m=bl(m,.7)[...,None]*(dep<1e8)[...,None]; 
    # ship
    h,s=at(R_,t); D=sea.ZS; x=shx(t); wy=HZ+sea.FOC*(sea.HE-h)/D; ang=-math.degrees(math.atan(s))*1.25+1.4*math.sin(3*tt+1); k=SK_*RS
    M=cv2.getRotationMatrix2D((HULLX,HULLY),-ang,k); M[:,2]+=(x*RS-HULLX,(wy+7.5)*RS-HULLY)
    wa=lambda a:cv2.warpAffine(a,M,(WW*RS,WH*RS),flags=cv2.INTER_AREA if 0 else cv2.INTER_LINEAR)
    pre=lambda a:bl(a,.55); a=wa(pre(SA)); c=wa(pre(SC_*SA[...,None]))/np.maximum(a,.02)[...,None]; c=np.minimum(c,255)*np.array((.66,.71,.74),np.float32)*(1-.16*E+.5*fl); ln=wa(LAN); fk=1+.10*math.sin(9*tt)+.07*math.sin(14*tt+1); c=c*(1-ln[...,None])+ln[...,None]*np.minimum(wa(pre(SC_*SA[...,None]))*1.5*fk,255)
    bd=wat*m+img*(1-m); front=np.clip((D+1.5-dep)/3,0,1)*m[...,0]; back=bd*(1-a[...,None])+c*a[...,None]; front=bl(front,.6)[...,None]; o=back*(1-front)+bd*front
    lx,ly=(M@np.array((305-280,1308-1066,1.))); gl=np.exp(-((xw-lx)**2+(yw-ly)**2)/(2*9.**2))*.55+np.exp(-((xw-lx)**2+(yw-ly)**2)/(2*34.**2))*.20; o=o+(gl*fk*(1-.96*front[...,0]))[...,None]*np.array((190,120,45),np.float32)
    o=spray(o,t)
    # rain, leaning with the wind
    if E>.01:
        r=np.zeros((WH*RS,WW*RS),np.float32); r8=np.zeros((WH*RS,WW*RS),np.uint8)
        for u,p,n,q in RA:
            if q>E*1.05: continue
            y=((t/DUR*n+p)%1)*1.15-.08; X=(u*1.35-.35)*WW*RS+y*WH*RS*.30; L=(26+26*q); cv2.line(r8,(int(X*8),int(y*WH*RS*8)),(int((X+L*.30)*8),int((y*WH*RS+L)*8)),int(60+110*q),1,cv2.LINE_AA,3)
        r=bl(r8,.8)/255; o=o*(1-.40*r[...,None])+np.array((150,160,168),np.float32)*(.40*(1+fl))*r[...,None]
    return cv2.resize(o,(WW,WH),interpolation=cv2.INTER_AREA)
# ---- inside, almost nothing moves: a flame that breathes, and steam that rises straight up
import ctypes
SW,SH,SX,SY=110,170,590,392      # steam box in painting pixels, cup opening near (640,549)
def steam():
    if os.path.exists("steam.npy"): return np.load("steam.npy")
    fp=np.ctypeslib.ndpointer(np.float32,flags="C"); cf=ctypes.c_float; L=ctypes.CDLL("./flame.so"); L.step.argtypes=[fp]*9+[ctypes.c_int]*2+[cf]*5; L.step.restype=None
    r=np.random.default_rng(6); z=lambda:np.zeros((SH,SW),np.float32); U,V,TT,S,Pp=z(),z(),z(),z(),z(); X=np.arange(SW)[None]; Y=np.arange(SH)[:,None]; w=np.zeros(SH,np.float32); fx=z(); o=np.zeros((900,SH,SW),np.float32); f=r.random(8)*TAU
    for i in range(900):
        t=i/30; src=0
        for k in range(4): src=src+np.exp(-((X-(50+(k-1.5)*9+3*math.sin(TAU*(k+2)*t/DUR+f[k])))/4.)**2-((Y-157)/1.8)**2)*(.6+.4*math.sin(TAU*(2*k+3)*t/DUR+f[k+4]))
        src=src.astype(np.float32); [L.step(U,V,TT,S,Pp,np.ascontiguousarray(src*.42),np.ascontiguousarray(src*.16),w,fx,SW,SH,.62,.070,.22,.006,.012) for _ in (0,1)]; o[i]=S
    q=o[540:900].copy(); e=sm(300,360,np.arange(360))[:,None,None]; q=q*(1-e)+o[180:540]*e; np.save("steam.npy",q.astype(np.float32)); return q
STM=steam(); yr,xr=np.mgrid[0:1024,0:1536].astype(np.float32)
FLM=np.exp(-((xr-595)/13)**2-((yr-468)/22)**2)*np.clip((484-yr)/8,0,1); GLO=np.exp(-np.hypot((xr-595)/190,(yr-470)/210)**1.4)[...,None]
rv=lambda pts,s:bl(cv2.fillPoly(np.zeros((1024,1536),np.float32),[np.array(pts,np.int32)],1.),s)
COLD=(rv([(1396,60),(1452,34),(1455,668),(1396,650)],3)*.8+rv([(780,655),(1392,655),(1440,676),(735,676)],3)*.9+rv([(738,40),(778,60),(778,650),(738,662)],3)*.45)[...,None]*(ROOM.mean(2,keepdims=True)/120)
STK=3.2
def frame_paint(t):
    t=t%DUR; tt=TAU*t/DUR; b=.55*math.sin(7*tt)+.3*math.sin(11*tt+1)+.25*math.sin(17*tt+2.2)
    d=FLM*(2.1*b)*np.clip((484-yr)/30,0,1); y0,y1,x0,x1=420,500,560,632; im=ROOM.copy(); im[y0:y1,x0:x1]=cv2.remap(ROOM,(xr+FLM*.7*math.sin(5*tt+.5)*np.clip((484-yr)/26,0,1))[y0:y1,x0:x1],(yr+d)[y0:y1,x0:x1],cv2.INTER_CUBIC)
    im=im*(1+GLO*.022*b)+COLD*flash(t)*np.array((17,22,28),np.float32)
    s=STM[int(round(t*30))%360]; a=(1-np.exp(-bl(s,1.0)*STK))[...,None]*.42; reg=im[SY:SY+SH,SX:SX+SW]; reg[:]=reg*(1-a)+np.array((236,206,160),np.float32)*a
    v=outside(t)*EDGE; im[WY:WY+WH,WX:WX+WW]=OLD*(1-GLASS)+v*GLASS; return im
def frame(t):
    im=frame_paint(t); c=im[CROP[1]:CROP[3],CROP[0]:CROP[2]]; f=cv2.resize(c,(FW,FH),interpolation=cv2.INTER_AREA); o=PAGE.copy(); o[Y0:Y0+FH,X0:X0+FW]=np.clip(f+.5,0,255).astype(np.uint8); return o
if __name__=="__main__" and len(sys.argv)>1 and sys.argv[1]=="p":
    import time; T=[float(x) for x in sys.argv[2:]]; s=time.time(); V=[frame(x) for x in T]; print((time.time()-s)/len(T)); Image.fromarray(np.hstack([v[Y0:Y0+FH,X0+440:X0+FW] for v in V])).save("p.png"); Image.fromarray(V[-1]).save("f.png"); print(STM.max(),STM[0].max(1)[::17]); Image.fromarray(np.hstack([cv2.resize(v[Y0+230:Y0+460,X0+230:X0+470],None,fx=2.6,fy=2.6,interpolation=cv2.INTER_CUBIC) for v in V[:3]])).save('l.png')

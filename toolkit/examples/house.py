import sys; sys.path[:0]=["../toolkit"]
from base import *
import book_page, ctypes
MODE=sys.argv[1] if len(sys.argv)>1 else ""
OUT="Penorga_Never_Good_To_You"; X0,Y0,PW,PH=64,548,952,635; SC=PW/1536.; G=.84
if not os.path.exists(OUT+".png"): book_page.still("house_raw.png",(0,0,1536,1024),["You can miss a place","that was never good to you."],None,OUT+".png",G,278)
P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); raw=np.asarray(Image.open("house_raw.png").convert("RGB")).astype(np.float32); sh=lambda a:cv2.resize(a.astype(np.float32),(PW,PH),interpolation=cv2.INTER_AREA); IM=sh(raw)
bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s); GAM=255*(np.arange(0,2561)/2560.)**G
yy,xx=np.mgrid[0:PH,0:PW].astype(np.float32); sx,sy=xx/SC,yy/SC; Yr,Xr=np.mgrid[0:1024,0:1536].astype(np.float32)
def poly(pts,s): m=np.zeros((1024,1536),np.uint8); cv2.fillPoly(m,[np.array(pts,np.int32)],255,cv2.LINE_AA); return bl(m/255.,s) if s else m/255.
# ---- sky, with house and bare tree lifted off it, so clouds can drift behind them
HOUSE=[(806,398),(826,292),(960,292),(978,279),(1000,291),(1112,289),(1110,246),(1143,244),(1143,288),(1219,288),(1241,394),(1224,399),(1226,482),(1269,497),(1255,508),(1255,640),(818,640),(818,505),(804,500),(818,494),(818,402)]
hm=poly(HOUSE,0); hd=cv2.dilate((hm>.02).astype(np.uint8),np.ones((9,9))); sk=np.clip(raw,0,255).astype(np.uint8); sk=cv2.inpaint(sk,hd,4,cv2.INPAINT_TELEA).astype(np.float32)
T=(Xr<450)&(Yr<600); clo=cv2.morphologyEx(sk.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19))).astype(np.float32); clo=bl(clo,1.2); tw=bl(((Xr<425)&(Yr<585)).astype(np.float32),8)[...,None]; ratio=np.clip(sk/np.maximum(clo,1),0,1); lum=ratio.mean(2); rt=np.clip((lum-.0)/.86,0,1); rt=np.where(lum>.80,1,rt)
SKY=sh(sk*(1-tw)+tw*np.where((rt>=1)[...,None],sk,clo)); RAT=sh((1-tw[...,0])+tw[...,0]*np.where(rt>=1,1,ratio.mean(2)))
hz=586; skm=sh(np.clip((hz-Yr)/5+.5,0,1)*(1-poly(HOUSE,.7)))[...,None]; low=np.clip((560-sy)/60,0,1)
# ---- lamplight
R=(slice(505,606),slice(856,962)); w=raw[R].mean(2); pane=np.zeros((1024,1536),np.float32); inside=poly([(870,520),(947,520),(947,592),(871,592)],0); L0=raw.mean(2); pane=np.clip(sum(poly(q,.55) for q in ([(871,520.),(904,520),(904,553),(871,553)],[(912,520),(947,520),(947,553),(912,553)],[(871,558),(904,558),(904,592),(871,592)],[(912,558),(947,558),(947,592),(912,592)])),0,1); PAN=sh(pane); BAR=sh(np.clip(poly([(862,512),(956,512),(956,600),(862,600)],1.)-pane,0,1))
u=(Xr-909)/38.; v=(Yr-556)/36.; cur=np.clip((np.abs(u)-.52)/.16,0,1); fold=.80+.20*np.sin(Xr*1.15+.6*np.sin(Yr/9)); lamp=np.exp(-((Xr-898)/19)**2-((Yr-549)/21)**2); room=(np.array((236,158,70))*(.62+.24*(1-v)*.5)[...,None]+np.array((60,64,52))*lamp[...,None]*1.6)*(1-.12*np.clip(v,0,1))[...,None]; curt=np.array((222,136,56))*(fold*(.78+.25*lamp))[...,None]; WIN=sh(room*(1-cur[...,None])+curt*cur[...,None])*(1+.10*((IM.mean(2)-IM.mean(2).min())/30).clip(0,1))[...,None]
GZ=FO=0; gz=np.clip((sy-624)/(150),0,None); cx_=909-6*gz; wd=62+118*gz; spill=np.exp(-(np.abs(sx-cx_)/wd)**2.6)*np.exp(-gz*1.25)*np.clip((sy-622)/10,0,1)*np.clip((860-sy)/120,0,1)
fence=np.clip((sh(((Yr>615)&(Yr<745)&(Xr>780)&(Xr<918)).astype(np.float32))),0,1); lm=IM.mean(2); greyish=np.clip((26-np.abs(IM[...,0]-IM[...,2]))/16,0,1)*np.clip((lm-60)/30,0,1); spill=spill*(1-.86*fence*greyish)
porch=np.exp(-((sx-1050)/70)**2-((sy-590)/60)**2); door=sh(poly([(1052,524),(1085,524),(1085,618),(1055,618)],1.5))*np.clip((40-lm)/25,0,1); sill=sh(poly([(858,596),(960,596),(960,603),(858,603)],.8))
halo=np.exp(-np.hypot((sx-909)/120,(sy-556)/110)**1.3); near=np.exp(-np.hypot((sx-900)/330,(sy-690)/170)**2)*(sy>610)
PUD=sh(poly([(815,836),(900,829),(948,834),(925,890),(905,925),(850,972),(790,1012),(760,1024),(575,1024),(600,985),(655,935),(690,905),(765,868)],2.))*np.clip((IM[...,2]-IM[...,0]+12)/16,0,1); rut=sh(poly([(1010,840),(1055,820),(1070,900),(1050,990),(985,1024),(960,1010),(1020,930)],5))*np.clip((IM[...,2]-IM[...,0]-6)/16,0,1)
refl=np.exp(-((sx-896)/30)**2)*np.exp(-((sy-890)/62)**2)
WARM=np.array((1.30,.84,.42),np.float32)
# ---- wind in the grass
gl=poly([(0,735),(560,725),(780,748),(870,772),(700,832),(560,880),(430,940),(350,1024),(0,1024)],9); gr_=poly([(1135,770),(1300,745),(1536,752),(1536,1024),(1215,1024),(1185,930),(1120,820)],9); GRS=sh(np.clip(gl+gr_,0,1))*np.clip((sy-705)/110,0,1)*(.55+.45*np.clip((sy-760)/220,0,1))
# ---- chimney smoke
fp=np.ctypeslib.ndpointer(np.float32,flags="C"); cf=ctypes.c_float; L=ctypes.CDLL("./flame.so"); L.step.argtypes=[fp]*9+[ctypes.c_int]*2+[cf]*5; L.step.restype=None
SW,SH=330,190; sxo,syo=668,-24; chx,chy=1127*SC-sxo,243*SC-syo
def smoke():
    if os.path.exists("hsmoke.npy") and os.path.getmtime("hsmoke.npy")>os.path.getmtime("house.py"): return np.load("hsmoke.npy")
    r=np.random.default_rng(3); z=lambda:np.zeros((SH,SW),np.float32); U,V,TT,S,Pp=z(),z(),z(),z(),z(); X=np.arange(SW)[None]; Y=np.arange(SH)[:,None]; wind=np.ascontiguousarray((.32+.30*np.clip((chy-np.arange(SH))/chy,0,1)).astype(np.float32)); fx=z(); U+=wind[:,None]; o=np.zeros((360,SH,SW),np.float32); base=np.exp(-((X-chx)/4.2)**2-((Y-chy)/2.2)**2)
    for i in range(int(3.8*30),360):
        t=i/30; e=float(sm(3.9,4.8,t)*(1-sm(7.9,8.7,t))); f=1+.35*math.sin(t*5.1)+.25*math.sin(t*8.7+1); [L.step(U,V,TT,S,Pp,np.ascontiguousarray((base*e*1.0*f).astype(np.float32)),np.ascontiguousarray((base*e*.40*f*r.uniform(.7,1.3)).astype(np.float32)),wind,fx,SW,SH,1.,.105,.30,.004,.007+.05*float(sm(9.0,11.0,t))) for _ in (0,1)]; o[i]=S*(1-float(sm(10.2,11.6,t)))
    np.save("hsmoke.npy",o); return o
SMK=smoke()
def lampon(t):
    e=float(sm(3.1,4.7,t)); k=1.
    if t>8.35: k=float(np.interp(t,[8.35,8.42,8.52,8.60,8.78,9.05],[1,.55,.82,.40,.10,0]))
    return e*k*(1+.018*math.sin(TAU*19*t/DUR)+.014*math.sin(TAU*31*t/DUR+1))
def frame(t):
    t=t%DUR; tt=TAU*t/DUR; E=lampon(t); dim=float(sm(.2,3.6,t)*(1-sm(9.2,11.9,t))); 
    # clouds: two copies half a cycle apart, each drifting right and swapped while unseen
    acc=0
    for k in (0,.5):
        ph=(t/DUR+k)%1; acc=acc+cv2.remap(SKY,xx-(ph-.5)*15*low,yy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)*(.5-.5*math.cos(TAU*ph))
    tr=np.clip((560-sy)/330,0,1)*np.clip(np.abs(sx-85)/230,.1,1); dx=tr*(1.0+1.1*np.sin(3*tt+sy/160+sx/210)+.5*np.sin(7*tt+sx/60)); ra=cv2.remap(RAT,xx-dx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); sky=acc*ra[...,None]
    gw=.6+.4*np.sin(2*tt-sx/330); d=GRS*gw*(2.7*(1+np.sin(4*tt-sx/75+sy/90))+1.5*np.sin(9*tt-sx/19+sy/27)+.8*np.sin(15*tt-sx/8.5+sy/13)); dp=PUD*(.8*np.sin(6*tt+sy/5.5)+.6*np.sin(10*tt+sy/3.1+sx/40)); img=cv2.remap(IM,xx-d-dp,yy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); img=img*(1-skm)+sky*skm
    s=SMK[int(round(t*30))%360]
    if s.max()>1e-4:
        reg=img[max(0,syo):syo+SH,sxo:min(PW,sxo+SW)]; s_=s[-syo:-syo+reg.shape[0],:reg.shape[1]]; keep=skm[:syo+SH,sxo:sxo+reg.shape[1]]; a=(1-np.exp(-1.5*bl(s_,.8)))[...,None]*.66*np.maximum(keep,0); reg[:]=reg*(1-a)+np.array((176,176,184))*a
    amb=1-.36*dim; out=img*amb*(1+dim*np.array((-.06,-.01,.07)))
    if E>0:
        add=spill*2.5+near*.20+porch*.10+sill*2.2+rut*np.exp(-((sy-880)/90)**2)*.25; out+=img*(add*E)[...,None]*WARM+(spill*E*7)[...,None]*WARM
        out+=(door*(.25+.75*np.clip((sy-540)/70,0,1))*E*8)[...,None]*WARM
        rx=cv2.remap(refl.astype(np.float32),xx-2.2*np.sin(sy/6.5+6*tt)-1.3*np.sin(sy/3.3-9*tt),yy,cv2.INTER_LINEAR); streak=.72+.28*np.sin(sy/4.1+8*tt+np.sin(sx/14)); out+=(rx*streak*PUD*E*165)[...,None]*np.array((1.15,.72,.34))
        out=out*(1-(BAR*E*.35)[...,None])+(BAR*E*20)[...,None]*WARM; pw=(PAN*min(1,E*1.05))[...,None]; out=out*(1-pw)+WIN*E*pw; out+=(halo*E*17)[...,None]*WARM+(bl(PAN,3.2)*E*46)[...,None]*WARM
    out=np.where(out>205,205+(1-np.exp(-(out-205)/40))*48,out); o=P.copy(); o[Y0:Y0+PH,X0:X0+PW]=np.interp(np.clip(out,0,255),np.arange(0,2561)/2560.*255,GAM).round().astype(np.uint8); return o
if MODE=="p":
    check(frame,[0,3,6]); c=lambda x:frame(x)[Y0:Y0+PH,X0:X0+PW]; Tm=[0,2.6,3.7,5.0,6.2,7.8,8.5,9.4,11.2]; F_=[c(x) for x in Tm]; Image.fromarray(np.vstack([np.hstack([cv2.resize(f,(620,414),interpolation=cv2.INTER_AREA) for f in F_[i:i+3]]) for i in (0,3,6)])).save("z.png"); Image.fromarray(np.vstack([np.hstack([F_[5],F_[5][:,:488]]),cv2.resize(np.hstack([F_[5][300:420,500:680],np.hstack([F_[k_][0:150,620:952][::2,::2] for k_ in (4,)]).repeat(2,0)[:120,:180]]),(1440,480),interpolation=cv2.INTER_CUBIC)])).save("e.png")
if MODE=="s": Image.fromarray(np.vstack([np.hstack([frame(x)[Y0:Y0+240,X0+500:X0+952] for x in g]) for g in ((5.6,6.4,7.2),(8.2,9.2,10.2))])).save("e.png")
if MODE=="r": run(frame,"house.wav",OUT+".mp4",crf=6)

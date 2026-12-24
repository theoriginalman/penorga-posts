import sys; sys.path[:0]=["../toolkit"]
from base import *
R=np.asarray(Image.open("devil_raw.png").convert("RGB"),np.float32); h_,w_=R.shape[:2]; yy,xx=np.mgrid[0:h_,0:w_].astype(np.float32); rng=np.random.default_rng(4)
ROT=np.load("devil_rot.npy").astype(np.float32); MK=np.load("devil_mask.npy")
G84=np.array([255*(i/255)**.84 for i in range(256)],np.float32)
# ---- the wall and the mirror with nothing hanging on them
sym=lambda p:np.array(p+[(1887-x,820-y) for x,y in p],np.float32)
OU=cv2.fitEllipse(sym([(1112,420),(1100,300),(1060,187),(985,107),(1096,560),(1045,668),(985,722)])); IN=cv2.fitEllipse(sym([(1079,420),(1070,310),(1035,215),(985,152),(1073,520),(1030,620),(975,685)]))
def reach_(E):        # distance from the centre to an oval, in every direction
    (cx,cy),(a,b),d=E; d=math.radians(d); ph=np.arctan2(yy-cy,xx-cx)-d; return (a/2*b/2)/np.sqrt((b/2*np.cos(ph))**2+(a/2*np.sin(ph))**2)
ro,ri=reach_(OU)+3,reach_(IN); rr=np.hypot(xx-943.5,yy-410)+1e-3; f_=(ro+ri-rr)/rr      # light falls from the left, so the turned rim is swapped inside out
SW=cv2.remap(ROT,(943.5+(xx-943.5)*f_).astype(np.float32),(410+(yy-410)*f_).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); k_=(sm(150,290,yy)*(xx<900))[...,None]; ROT=ROT*(1-k_)+SW*k_
def inside(E,grow=0): m=np.zeros((h_,w_),np.uint8); cv2.ellipse(m,(E[0],(E[1][0]+2*grow,E[1][1]+2*grow),E[2]),255,-1,cv2.LINE_AA); return m.astype(np.float32)/255
z=np.zeros((h_,w_),np.uint8); cv2.fillPoly(z,[np.array([(645,140),(700,120),(820,52),(900,50),(905,135),(893,190),(900,300),(885,420),(850,480),(790,560),(700,560),(640,470)],np.int32)],255); Z=cv2.GaussianBlur(z,(0,0),7).astype(np.float32)/255
wall=np.roll(R,250,1); lw=cv2.GaussianBlur(R,(0,0),30); lt=cv2.GaussianBlur(wall,(0,0),30); tgt=np.array(lw[300,600]); gx=np.linspace(0,1,w_)[None,:,None]; wall=wall*(tgt*.93/np.maximum(lt,4))
gl=cv2.remap(R,np.where(xx<900,1032+(900-xx)*.52,xx).astype(np.float32),yy,cv2.INTER_LINEAR); gb=sm(872,906,xx)[...,None]*sm(330,300,yy)[...,None]; gl=gl*(1-gb)+R*gb; gl=.55*gl+.45*cv2.GaussianBlur(gl,(0,0),9); gl*=(1-.16*sm(900,800,xx))[...,None]
o=inside(OU,4)[...,None]; n=inside(IN,-1)[...,None]; sh=(inside(OU,14)-inside(OU,0)); sh=cv2.GaussianBlur(np.clip(sh,0,1),(0,0),6)[...,None]
fill=wall*(1-.35*sh); fill=fill*(1-o)+ROT*o; fill=fill*(1-n)+gl*n; PL=R*(1-Z[...,None])+fill*Z[...,None]
PV=np.array((957.,103.)); rg=R[58:106,836:886].copy(); a=np.exp(-(((np.mgrid[0:48,0:50][1]-24)/19)**6+((np.mgrid[0:48,0:50][0]-23)/19)**6))[...,None]; X,Y=int(PV[0]-24),int(PV[1]-26); PL[Y:Y+48,X:X+50]=PL[Y:Y+48,X:X+50]*(1-a)+rg*a
CR=(126,40,1410,940); SC=952/1410.; P=None
page=np.asarray(Image.open("Penorga_The_Devil.png").convert("RGB")).copy(); PW,PH=952,635
BASE=cv2.resize(PL[40:980,126:1536],(PW,PH),interpolation=cv2.INTER_AREA)
# ---- the mask: turned so that it hangs straight, over the face in the glass
mc=np.array((768-650.,368-140.)); th0=math.radians(-12.5); MS=.96; FACE=np.array((958.,432.)); 
M4=MK.copy(); M4[...,:3]*=1; bw=M4.shape[1]; bh=M4.shape[0]
Yo,Xo=np.mgrid[0:PH,0:PW].astype(np.float32); Xr=Xo/SC+126; Yr=Yo/SC+40
def ang(t):
    A=pulse(t,.9,5.2,6.6,10.9); return math.radians(41)*A*math.sin(TAU*(t-1.6)/4.0+math.pi)     # a long slow pendulum: small, wide, wide, small
def seg(a,b,wd):         # distance to a cord
    d=b-a; L=float(np.hypot(*d)); s=((Xr-a[0])*d[0]+(Yr-a[1])*d[1])/L; e=((Xr-a[0])*-d[1]+(Yr-a[1])*d[0])/L; sag=0; k=np.clip(wd+.6-np.abs(e),0,1)*((s>0)&(s<L)); return k,s,e
face0=BASE.copy()
def frame(t):
    t=t%DUR; F=BASE.copy()
    # the man breathes
    q=.5-.5*math.cos(TAU*3*t/DUR); r=(slice(195,455),slice(470,690)); y=Yo[r]; x=Xo[r]; hh=sm(425,300,y)*sm(478,520,x)*(1-sm(620,665,x))*sm(198,215,y); F[r]=cv2.remap(BASE,(x).astype(np.float32),(y+hh*1.9*q).astype(np.float32),cv2.INTER_LINEAR)
    th=ang(t); lag=.16*(ang(max(t-.12,0))-th)*3; c,s=math.cos(th),math.sin(th); arm=FACE-PV; cen=PV+np.array((c*arm[0]-s*arm[1],s*arm[0]+c*arm[1])); tw=th+lag
    def tomask(ox,oy,grow=1.):
        dx,dy=Xr-ox-cen[0],Yr-oy-cen[1]; a=tw+th0; ca,sa=math.cos(a),math.sin(a); return (ca*dx+sa*dy)/(MS*grow)+mc[0],(-sa*dx+ca*dy)/(MS*grow)+mc[1]
    # its shadow falls to the lower right, softer on the wall than on the glass
    u,v=tomask(24,17); S=cv2.remap(M4[...,3],u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)/255; S=cv2.GaussianBlur(S,(0,0),6.5); F*=(1-.62*S)[...,None]
    ct,st=math.cos(tw),math.sin(tw)
    for sx in (-38,40):
        e=cen+np.array((ct*sx+st*118,st*sx-ct*118))
        k,_,_=seg(PV+(12,8),e+(14,10),2.4); F*=(1-.4*cv2.GaussianBlur(k.astype(np.float32),(0,0),1.6))[...,None]
        k,ss,ee=seg(PV+(0,4),e,2.7); tw_=.62+.38*np.sin(ss/2.6+ee*1.1); col=np.array((150,122,84),np.float32)*(tw_*(1-.16*(ee+2)))[...,None]; F=F*(1-k[...,None])+col*k[...,None]
    u,v=tomask(0,0); m=cv2.remap(M4,u.astype(np.float32),v.astype(np.float32),cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); a=m[...,3:]/255; F=F*(1-a)+m[...,:3]*a
    O=page.copy(); O[548:548+PH,64:64+PW]=np.interp(np.clip(F,0,255),np.arange(256),G84).astype(np.uint8); return O
# softer sampling for the smaller size
M4[...,:3]=cv2.GaussianBlur(M4[...,:3],(0,0),.55)
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[0,4.6,6.6]); T=[0,2.6,3.6,4.6,5.6,6.6,7.6,8.6,10.5]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[548:1183,64:1016],(660,440),interpolation=cv2.INTER_AREA) for x in T[i:i+3]]) for i in range(0,9,3)])).save("z.png")
        Image.fromarray(np.hstack([frame(x)[552:1040,380:860] for x in (0,4.6,6.6)])).save("e.png")
    else: run(frame,"devil.wav","Penorga_The_Devil.mp4")

import sys; sys.path[:0]=["../toolkit"]
from base import *
import book_page, ctypes
OUT="Penorga_Stood_Up_To_Live"; X0,Y0,PW,PH=64,548,952,635; SC=PW/1536.
if not os.path.exists(OUT+".png"): book_page.still("room_raw.png",(0,0,1536,1024),["How vain it is to sit down to write","when you have not stood up to live."],"Henry David Thoreau",OUT+".png",.86,232)
P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); raw=np.asarray(Image.open("room_raw.png").convert("RGB")); IM=cv2.resize(raw,(PW,PH),interpolation=cv2.INTER_AREA).astype(np.float32)
bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s); GAM=(255*(np.arange(0,2561)/2560.)**.86)
yy,xx=np.mgrid[0:PH,0:PW].astype(np.float32); sx,sy=xx/SC,yy/SC            # painting coordinates
def mask(pts,s=.8): m=np.zeros((PH*2,PW*2),np.uint8); cv2.fillPoly(m,[np.round(np.array(pts)*SC*2).astype(np.int32)],255,cv2.LINE_AA); return bl(cv2.resize(m,(PW,PH),interpolation=cv2.INTER_AREA)/255.,s)
DOOR=mask([(1063,55),(1370,52),(1371,583),(1064,577)],.5); FLOOR=mask([(745,560),(1010,598),(1064,579),(1371,585),(1392,603),(1536,606),(1536,1024),(745,1024)]); DESK=mask([(200,457),(765,496),(740,520),(125,862),(0,806),(0,503)]); 
BOT=np.maximum(mask([(203,432),(243,432),(257,470),(256,512),(192,515),(190,470)]),mask([(222,437),(233,437),(262,392),(299,300),(299,268),(262,305),(226,390)],1.2)); LW=np.clip(1-sx/300,0,1)*(1-DESK)*(sy<520)
# ---- the room as a camera sees it: horizon and vanishing point read off the floorboards
VX,VY,FO=1183.,320.,1300.; HF,HD,HS=1.60,.84,.79; ZW=FO*HF/275.; DX=((1063-VX)/FO*ZW,(1370-VX)/FO*ZW); DY=(-HF,(VY-54)/FO*ZW)
prj=lambda p:np.stack([VX+FO*p[...,0]/p[...,2],VY-FO*p[...,1]/p[...,2]],-1)
def plane(h): z=FO*h/np.maximum(sy-VY,14); return np.stack([(sx-VX)/FO*z,np.full_like(z,-h),z],-1).astype(np.float32)
PF,PD=plane(HF),plane(HD)
def beam(p,a,b,soft=.10):      # is this point in the sun that comes through the door
    dz=np.maximum(ZW-p[...,2],0); X=p[...,0]+a*dz; Y=p[...,1]+b*dz; s=.02+soft*dz*.22; e=lambda v,lo,hi:np.clip((v-lo)/s*.5+.5,0,1)*np.clip((hi-v)/s*.5+.5,0,1); return e(X,*DX)*np.clip((DY[1]-Y)/s*.5+.5,0,1)
# ---- time
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
T0,T1=4.75,5.75                                            # the wind takes the edge; the page leaves the desk
sun=lambda t:float(sm(.9,2.6,t)*(1-sm(9.3,11.5,t)))
def ang(t): u=float(np.clip((t-.9)/4.1,0,1)); u=u*u*(3-2*u)*.6+u*.4; return .02+1.0*u+.10*float(sm(5,11,t)), .30+.10*u
# ---- the air in the room, seen where the sun crosses it
q=8; ax,ay=np.meshgrid((np.arange(PW//q)+.5)*q/SC,(np.arange(PH//q+1)+.5)*q/SC); zs=np.linspace(1.4,ZW-.02,34); zfl=np.where(ay>VY+20,FO*HF/np.maximum(ay-VY,1),99); in_desk=cv2.resize(DESK,(PW//q,PH//q+1),interpolation=cv2.INTER_AREA)>.5; lim=np.minimum(zfl,np.where(in_desk|((ax<745)&(ay>560)),FO*HD/np.maximum(ay-VY,1),99)); RAY=np.stack([(ax[...,None]-VX)/FO*zs,-(ay[...,None]-VY)/FO*zs,np.broadcast_to(zs,ax.shape+(34,))],-1); RIN=(zs<lim[...,None])
def air(a,b): v=(beam(RAY,a,b,.2)*RIN*(.35+.65*(zs/ZW)**1.5)).sum(-1)/34; return cv2.resize(cv2.GaussianBlur(v.astype(np.float32),(0,0),.9),(PW,PH),interpolation=cv2.INTER_CUBIC).clip(0)
# ---- dust
r=np.random.default_rng(6); ND=420; dz_=r.uniform(1.8,ZW-.1,ND); DU=np.stack([r.uniform(-3.4,1.6,ND),r.uniform(-1.5,1.3,ND),dz_],1); dph=r.uniform(0,TAU,(ND,4)); dk=r.integers(1,3,(ND,3)); dsz=r.uniform(.55,1.25,ND); db=r.uniform(.35,1,ND)
# ---- the sheet of paper
A_=np.array; un=lambda y,x,h:A_([(x-VX)/FO*(FO*h/(y-VY)),-h,FO*h/(y-VY)]); BL_,BR_,TR_,TL_=un(574,226,HS),un(598.5,418,HS),un(529,541,HS),un(511,371,HS)
NU,NV=30,22; U,V=np.meshgrid(np.linspace(0,1,NU+1),np.linspace(0,1,NV+1)); P00=((1-U)*(1-V))[...,None]*BL_+(U*(1-V))[...,None]*BR_+(U*V)[...,None]*TR_+((1-U)*V)[...,None]*TL_
nrm=lambda v:v/np.linalg.norm(v); RM=(BR_+TR_)/2; E1=nrm((BL_+TL_)/2-RM); E2=TL_-BL_+TR_-BR_; E2=nrm(E2-E1*(E2@E1)); EN=nrm(np.cross(E1,E2)); EN=EN*np.sign(EN[1]); WU=np.linalg.norm((BL_+TL_)/2-RM); WV=(np.linalg.norm(TL_-BL_)+np.linalg.norm(TR_-BR_))/2; S_=(1-U); CEN=P00.mean((0,1))
def rotv(v,k,a): k=nrm(k); return v*math.cos(a)+np.cross(k,v)*math.sin(a)+k*(k@v)*(1-math.cos(a))
from scipy.interpolate import PchipInterpolator as PC, CubicSpline as CS
kt=[T1-.15,6.15,6.65,7.2,7.75,8.15,8.6,9.2,9.9,10.7,11.6]; kp=A_([CEN+A_([.02,.12,.02]),(-2.62,-.28,4.55),(-2.0,.16,4.85),(-1.2,.10,5.45),(-.42,-.14,6.35),(.10,-.02,7.5),(.36,.32,9.4),(.55,.95,13.5),(.35,1.9,22.),(1.3,4.2,44.),(4.6,10.5,105.)]); lp=kp.copy(); lp[:,2]=np.log(kp[:,2]); lp[:,:2]=kp[:,:2]/kp[:,2:]; PATH=CS(kt,lp)
def sheet(t):
    if t<T0 or t>11.6: return None
    pe=float(sm(T0,T1+.25,t)); fl=float(sm(T1-.15,T1+.85,t)); w=t-T0; amp=.42*pe*(1-.25*fl); s=S_[0]
    kap=(2.1*sm(T0,T1-.05,t)*(1-sm(T1,T1+.7,t))+.75*fl*math.sin(1.9*(t-T1)+.4)); ph=TAU*(1.55*w)
    out=[]
    for j in range(NV+1):      # an unstretched strip that bends and carries a travelling wave
        v=j/NV; th=kap*s**(1.6-.6*fl)+amp*(s**(1.2-1.0*fl) if fl<1 else 1)*np.sin(3.6*s-ph+.9*v)*1.0+.16*pe*np.sin(2.*v*3-ph*.7)*s; ds=WU/NU; o=np.argsort(s); c=np.zeros(NU+1); z=np.zeros(NU+1); ct,st=np.cos(th[o]),np.sin(th[o]); c[1:]=np.cumsum((ct[1:]+ct[:-1])/2)*ds; z[1:]=np.cumsum((st[1:]+st[:-1])/2)*ds; ci,zi=np.zeros(NU+1),np.zeros(NU+1); ci[o]=c; zi[o]=z; out.append((ci,zi))
    c=A_([o[0] for o in out]); z=A_([o[1] for o in out]); wv=(V-.5)*WV
    if fl>0: c=c-fl*c.mean(); z=z-fl*z.mean()
    e1,e2,en=E1,E2,EN; f=t-T1+.15
    if fl>0:
        ro=-fl*(1.35*float(sm(0,1.0,f))+.20*math.sin(2.3*f)+1.9*max(0,f-2.35)); pi_=fl*(.30*math.sin(1.7*f)); ya=fl*(-.5*sm(0,3,f)+.3*math.sin(1.2*f)); 
        for k,a in ((e2,ro),(e1,pi_),(A_([0.,1,0]),ya)): e1,e2,en=rotv(e1,k,a),rotv(e2,k,a),rotv(en,k,a)
    size=1-.52*float(sm(T1+.2,8.0,t)); org=RM*(1-fl)
    if t>=T1-.15: l=PATH(t); zc=math.exp(l[2]); org=org+fl*A_([l[0]*zc,l[1]*zc,zc])
    p=org+size*(c[...,None]*e1+z[...,None]*en+wv[...,None]*e2); flat=RM+(S_*WU)[...,None]*E1+wv[...,None]*E2; return p+(P00-flat)*(1-fl)
L=ctypes.CDLL("./mesh.so"); fp=np.ctypeslib.ndpointer(np.float32,flags="C"); u8=np.ctypeslib.ndpointer(np.uint8); L.mesh.argtypes=[u8,ctypes.c_int,ctypes.c_int,u8,ctypes.c_int,ctypes.c_int,fp,fp,np.ctypeslib.ndpointer(np.int32),ctypes.c_int,ctypes.c_float]
TS=256; quad=np.float32([(226,574),(418,598.5),(541,529),(371,511)]); H_=cv2.getPerspectiveTransform(np.float32([(-4,-4),(TS+4,-4),(TS+4,TS+4),(-4,TS+4)]),quad); PT=cv2.warpPerspective(raw,H_,(TS,TS),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP).astype(np.float32); PT0=PT.copy(); PM=PT.mean((0,1)); SV=np.stack([U*(TS-3)+1,V*(TS-3)+1],-1).reshape(-1,2).astype(np.float32); q_=np.arange((NU+1)*(NV+1)).reshape(NV+1,NU+1); a_,b_,c_,d_=q_[:-1,:-1].ravel(),q_[:-1,1:].ravel(),q_[1:,:-1].ravel(),q_[1:,1:].ravel(); TRI=np.concatenate([np.stack([a_,b_,c_],1),np.stack([b_,d_,c_],1)]).astype(np.int32)
rim=np.concatenate([q_[0],q_[1:,-1],q_[-1,::-1][1:],q_[::-1,0][1:-1]])
def drop(p,h,a,b):         # shadow of the sheet on a level surface, along the sun
    s=(p[...,1]+h)/b; g=np.stack([p[...,0]-a*s,np.full(s.shape,-h),p[...,2]-s],-1); ok=(g[...,2]>.7).all() and (s>-.05).all(); m=np.zeros((PH,PW),np.uint8)
    if not ok: return m.astype(np.float32),0
    sc=prj(g).reshape(-1,2)*SC
    for t_ in TRI: cv2.fillConvexPoly(m,np.round(sc[t_]*16).astype(np.int32),255,cv2.LINE_AA,4)
    return m.astype(np.float32)/255,float(s.mean())
def render(p,t,a,b,S,amb):
    g=np.gradient(p,axis=(0,1)); n=np.cross(g[1],g[0]); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-9; ld=nrm(A_([a,b,1.])); nd=n@ld; view=-p/np.linalg.norm(p,axis=-1,keepdims=True); front=np.sign((n*view).sum(-1)); same=np.sign(nd)==front; lit=beam(p,a,b) if p[...,2].mean()<ZW else np.ones(U.shape); up=np.abs(n[...,1]); I=amb*(.62+.38*up)+S*lit*np.abs(nd)*np.where(same,1.15,.72)
    far=float(np.clip((p[...,2].mean()-ZW)/3,0,1)); I=I*(1-far)+far*(.92+.45*S*(.35+.65*np.abs(nd))); wm=np.clip(S*lit,0,1)*np.where(same,.6,1.); I=cv2.resize(I.astype(np.float32),(TS,TS),interpolation=cv2.INTER_CUBIC); wm=cv2.resize(wm.astype(np.float32),(TS,TS)); tx=PT*I[...,None]*(1+wm[...,None]*np.array((.10,.02,-.08))); tx=np.ascontiguousarray(np.dstack([np.clip(tx,0,252),np.full((TS,TS),255.)]).astype(np.uint8))
    s=(prj(p)*SC*2).reshape(-1,2).astype(np.float32); z=p[...,2].ravel()[TRI].mean(1); tr=np.ascontiguousarray(TRI[np.argsort(-z)]); C=np.zeros((PH*2,PW*2,3),np.uint8); M=C.copy(); wt=np.full((TS,TS,4),255,np.uint8); L.mesh(C,PW*2,PH*2,tx,TS,TS,SV,s,tr,len(tr),1.); L.mesh(M,PW*2,PH*2,wt,TS,TS,SV,s,tr,len(tr),1.); return cv2.resize(C,(PW,PH),interpolation=cv2.INTER_AREA).astype(np.float32),cv2.resize(M,(PW,PH),interpolation=cv2.INTER_AREA).astype(np.float32)[...,:1]/255
# ---- outside: the wind in the grass, always the same way
gr=sm(338,560,sy)*DOOR; path_=np.exp(-((sx-(1215+20*np.sin((sy-450)/60)))/26)**2)*(sy>440); gr=gr*(1-.7*path_)
WARM=np.array((1.18,.86,.56),np.float32); D3=DOOR[...,None]; near=np.exp(-np.hypot((sx-1215)/520,(sy-600)/330)**2)
STK=mask([(225,572),(370,510),(542,528),(542,546),(419,618),(224,593)],.7); TOPP=mask([(226,574),(371,511),(541,529),(418,598)],.7)
FN=np.clip((760-sy)/170,0,1)      # the boards by the door are already bright
def frame(t):
    t=t%DUR; S=sun(t); a,b=ang(t); tt=TAU*t/DUR
    d=gr*(3.1*np.sin(sx/21-4*tt+sy/33)+1.7*np.sin(sx/9.5-7*tt+sy/14)+1.4*(1+np.sin(sx/70-2*tt)))*.62; img=cv2.remap(IM,xx-d,yy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    gust=float(sm(T0-.3,T0+.4,t)*(1-sm(6.6,8.2,t))); fe=np.clip((440-sy)/170,0,1)*(sx<330)*(sy>255)*(sx>205)
    if gust>0: dd=fe**1.6*gust*(5.2+2.6*np.sin(TAU*3.1*(t-T0)-sy/60)); img=cv2.remap(img,xx-dd*(BOTW),yy,cv2.INTER_LINEAR)
    p=sheet(t); LF=beam(PF,a,b)*FLOOR; LD=beam(PD,a,b)*DESK; occ=0
    if p is not None and p[...,2].mean()<ZW:
        for h,which in ((HF,0),(HS,1)):
            m,dist=drop(p,h,a,b)
            if dist>0 or which: 
                m=bl(m,.7+dist*2.4)*(1-.10*min(dist,3)); 
                if which: LD=LD*(1-m)
                else: LF=LF*(1-m)
        hgt=float((p[...,1]+HS).mean()); m,_=drop(p,HS,.0001,6.); occ=bl(m,1.2+16*hgt)*.45*math.exp(-hgt*2.2)*DESK*float(sm(T0,T0+.3,t))
    amb=.80+S*(.18+.30*near+.16*LW); out=img*amb[...,None]*(1+S*np.array((.05,.0,-.05))); out=out*(1-np.expand_dims(np.asarray(occ,np.float32)*np.ones((PH,PW),np.float32),-1))
    lum=img.mean(2); gl=(LF*(2.35-.75*FN)+LD*(2.3-1.9*STK+.22*TOPP))*S; glb=BOT*S*beam(PD[int(505*SC),int(225*SC)][None],a,b)[0]*.9; out+=img*(gl+glb)[...,None]*WARM+((LF*9+LD*9*(1-STK))*S)[...,None]*WARM
    v=air(a,b)*S; out=out*(1-.10*np.clip(v*2,0,1))[...,None]+(v*104)[...,None]*np.array((1.,.80,.55))
    # the morning itself
    side=np.clip((sx-1063)/307,0,1); o2=img*(.90+S*(.20+.22*side*np.exp(-np.abs(sy-262)/130)+.20*sm(330,420,sy)))[...,None]*(1+S*np.array((.07,.01,-.09))); out=out*(1-D3)+o2*D3
    # dust in the light
    if S>.02:
        for k in range(ND):
            x,y_,z=DU[k,0]+.10*math.sin(dk[k,0]*tt+dph[k,0])+.22*gust*math.sin(tt*2+dph[k,3]),DU[k,1]+.09*math.sin(dk[k,1]*tt+dph[k,1]),DU[k,2]+.10*math.sin(dk[k,2]*tt+dph[k,2]); i=float(beam(A_([x,y_,z]),a,b))*S*db[k]*(.55+.45*math.sin(3*tt+dph[k,3]*3))
            if i<.05: continue
            X=(VX+FO*x/z)*SC; Y=(VY-FO*y_/z)*SC; xi,yi=int(X),int(Y)
            if 3<xi<PW-4 and 3<yi<PH-4 and not (z>FO*HF/max((yi/SC-VY),1) ):
                ox,oy=OX_+xi-X,OY_+yi-Y; g=np.exp(-(ox*ox+oy*oy)/(1.1*dsz[k]*(3.6/z)**.8))*i*88; out[yi-3:yi+4,xi-3:xi+4]+=g[...,None]*np.array((1.,.86,.62))
    if p is not None:
        c,m=render(p,t,a,b,S,.80+S*(.18+.10)); 
        if p[...,2].mean()>ZW: c,m=c*D3,m*D3
        out=out*(1-m)+c
    out=np.where(out>176,176+(1-np.exp(-(out-176)/70))*74,out)
    o=P.copy(); o[Y0:Y0+PH,X0:X0+PW]=np.interp(np.clip(out,0,255),np.arange(0,2561)/2560.*255,GAM).round().astype(np.uint8); return o
OY_,OX_=np.mgrid[-3:4,-3:4].astype(np.float32); BOTW=np.clip(bl(mask([(222,437),(233,437),(262,392),(299,300),(299,268),(262,305),(226,390)],1.),3)*2.2,0,1)
if __name__=="__main__":
    if sys.argv[1]=="p":
        import time; a0=time.time(); check(frame,[0,3,6.5]); print("sec",round(time.time()-a0,1)); c=lambda x:frame(x)[Y0:Y0+PH,X0:X0+PW]; Tm=[2.4,3.4,4.95,5.4,5.9,6.4,6.8,7.2,7.6,8.0,8.5,9.4]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(c(x),(620,414),interpolation=cv2.INTER_AREA) for x in Tm[i:i+3]]) for i in range(0,12,3)])).save("z.png"); Image.fromarray(np.vstack([c(0),c(6.5)])).save("e.png")
    else: run(frame,"room.wav",OUT+".mp4",crf=6)

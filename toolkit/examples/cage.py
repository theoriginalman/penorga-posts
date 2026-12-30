import sys; sys.path[:0]=["../toolkit"]
from base import *
import book_page
MODE=sys.argv[1] if len(sys.argv)>1 else ""
OUT="Penorga_Open_Cage"; X0,Y0,PW,PH=64,548,952,635; SC=PW/1536.; G=.86
if not os.path.exists(OUT+".png"): book_page.still("cage_raw.png",(0,0,1536,1024),["You can miss a place","that was never good to you."],None,OUT+".png",G,278)
P=np.asarray(Image.open(OUT+".png").convert("RGB")).copy(); raw=np.asarray(Image.open("cage_raw.png").convert("RGB")).astype(np.float32); sh=lambda a:cv2.resize(a.astype(np.float32),(PW,PH),interpolation=cv2.INTER_AREA)
bl=lambda a,s:cv2.GaussianBlur(a.astype(np.float32),(0,0),s); GAM=255*(np.arange(0,2561)/2560.)**G
yy,xx=np.mgrid[0:PH,0:PW].astype(np.float32); sx,sy=(xx+.5)/SC,(yy+.5)/SC; Yr,Xr=np.mgrid[0:1024,0:1536].astype(np.float32)
def poly(pts,s=.8): m=np.zeros((1024,1536),np.uint8); cv2.fillPoly(m,[np.array(pts,np.int32)],255,cv2.LINE_AA); return bl(m/255.,s)
# ---- cut the cage out of the painting, bar by bar
g=raw.mean(2); bg=bl(cv2.morphologyEx(np.clip(bl(g,1),0,255).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(61,61))),12); M=np.clip((.82-g/bg)/.18,0,1)
zone=np.maximum(poly([(645,430),(665,372),(735,370),(735,300),(790,215),(856,196),(856,145),(912,145),(912,196),(990,225),(1036,320),(1038,690),(728,690),(728,584),(655,584),(655,500),(645,490)],1),poly([(872,0),(897,0),(897,160),(872,160)],1)); M=M*zone
el=lambda cy,b:[(883+150*math.cos(a),cy+b*math.sin(a)) for a in np.linspace(0,TAU,90)]
tray=np.maximum(poly(el(615,18)),np.maximum(poly([(733,615),(1033,615),(1033,662),(733,662)]),poly(el(663,21)))); perch=poly([(757,493),(1010,493),(1017,500),(1010,508),(757,508)]); M=np.maximum(M,np.maximum(tray,perch)); M=np.clip(M,0,1)
WALL=cv2.inpaint(np.clip(raw,0,255).astype(np.uint8),(cv2.dilate(M,np.ones((3,3)))>.12).astype(np.uint8),5,cv2.INPAINT_TELEA).astype(np.float32); gr=raw-bl(raw,4); WALL+=(np.roll(gr,460,1)*(cv2.dilate(M,np.ones((3,3)))>.12)[...,None])
# ---- iron that turns to gold: light comes from the left, so each bar shines on its left side
metal=np.clip(M-perch*(1-np.clip((.60-g/bg)/.1,0,1))-0,0,1); fe=np.clip((g-78)/40,0,1)*poly([(850,606),(904,606),(904,634),(850,634)],1.5); metal=metal*(1-fe)
hl=np.clip(bl(M,.8)-np.roll(bl(M,.8),2,1),0,1)*(1-tray*.6); det=np.clip(g/np.maximum(bl(g*M,9)/np.maximum(bl(M,9),.05),8),.45,1.9)
cyl=np.exp(-((Xr-812)/62)**2)+.25*np.exp(-((Xr-985)/30)**2); body=.42+.34*(det-1); body=body+tray*(np.where(Yr>632,.62*cyl-.06,-.20)); rim=(poly(el(616,18),.6)-poly(el(619,18),.6)).clip(0,1)+(poly(el(663,21),.6)-poly(el(660,21),.6)).clip(0,1)
GOLD=(np.array((226,150,52),np.float32)*np.clip(body,.08,1.3)[...,None]+np.array((255,214,128),np.float32)*(1.25*hl+.35*rim*cyl)[...,None])*metal[...,None]; WOOD=raw*np.array((1.9,1.35,.80))*((1-metal)*(1-fe))[...,None]; FEA=raw*np.array((1.55,1.35,1.02))*fe[...,None]
Mw=M[...,None]; Wd,Cd,Md=sh(WALL),sh(raw*Mw),sh(M)[...,None]; Gd=sh((GOLD+WOOD+FEA)*Mw); Ms=bl(M,1.0)
fl=np.clip((sy-888)/6,0,1); side=np.clip((140-sx)/4,0,1); far=np.clip(1-sx/900,0,1); pane=sh(poly([(10,0),(74,0),(74,712),(10,722)],1.)*np.clip((raw[...,2]-raw[...,0]-4)/18,0,1)); frame_=np.clip((136-sx)/5,0,1)*(1-pane)*np.clip((985-(sx*.0)-sy-np.clip((140-sx)*-.32,-60,0)*0)/8,0,1)*np.clip((1020-sx*.32-sy)/10+.5,0,1)
# ---- the sun through the window: exact projection on the wall, and on the cage in front of it
DZ,Z1,Z2,YT,YB=128.,330.,960.,-290.,470.
def patch(X,Y,a,b,s):
    z=(X-135)/a; y=Y-z*b; e=lambda v,k:np.clip(v/k+.5,0,1); w=e((z-Z1),s/a)*e((Z2-z),s/a)*e(y-YT,s)*e(YB-y,s)
    for zc in (Z1+(Z2-Z1)/3,Z1+(Z2-Z1)*2/3): w=w*(1-e(9-np.abs(z-zc)*a,s))
    for yc in (YT+190,YT+380,YT+570): w=w*(1-e(8-np.abs(y-yc),s))
    return w.astype(np.float32)
def shadow(a,b):
    out=0
    for k in (1.0,): out=np.maximum(out,cv2.remap(Ms,(sx-DZ*a*k-.5).astype(np.float32),(sy-DZ*b*k-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE if False else cv2.BORDER_CONSTANT)*(1. if k==1 else .80))
    top=np.clip((DZ*b+4-sy)/4,0,1)*np.clip(1-np.abs(sx-884-DZ*a)/5,0,1); return np.maximum(bl(np.clip(out*1.25,0,1),.45),bl(top,.6))
r=np.random.default_rng(5); ND=150; DU=np.stack([r.uniform(330,1330,ND),r.uniform(20,870,ND),r.uniform(20,420,ND)],1); dph=r.uniform(0,TAU,(ND,4)); dk=r.integers(1,3,(ND,2)); db=r.uniform(.3,1,ND)
OYm,OXm=np.mgrid[-3:4,-3:4].astype(np.float32)
def sun(t): return float(sm(.9,2.9,t)*(1-sm(8.0,10.3,t)))
def ang(t): u=float(np.clip((t-.7)/9.8,0,1)); return 1.08+.34*u,1.16-1.0*u
def frame(t):
    t=t%DUR; S=sun(t); a,b=ang(t); tt=TAU*t/DUR; low=float(np.clip((t-3)/6.5,0,1)); col=np.array((1.22,.86-.09*low,.46-.14*low),np.float32)
    amb=(.80+S*(.20+.10*far))[...,None]*(1+S*np.array((.05,.0,-.06))); wall=Wd*amb; cage=Cd*amb
    if S>0:
        w=patch(sx,sy,a,b,9.)*(1-fl)*(1-side); shd=shadow(a,b); li=w*(1-.96*shd); wall=wall+Wd*(li*S*.80)[...,None]*col+(li*S*6)[...,None]*col
        c=patch(sx+DZ*a,sy+DZ*b,a,b,7.); warm=col/np.array((1.22,.86,.46)); cage=cage*(1-(c*S*.45)[...,None])+Gd*((c*1.0+.05)*S)[...,None]*warm
        wall=wall+Wd*(pane*S)[...,None]*np.array((1.7,.75,.05))+Wd*(frame_*S*.55)[...,None]*col
        glow=bl(sh_g*c,7)*S
    out=wall*(1-Md)+cage
    if S>0: out+=glow[...,None]*np.array((34,20,7))
    if S>.03:
        for k in range(ND):
            X=DU[k,0]+22*math.sin(dk[k,0]*tt+dph[k,0]); Y=DU[k,1]+20*math.sin(dk[k,1]*tt+dph[k,1])+8*math.sin(3*tt+dph[k,2]); z=DU[k,2]; i=float(patch(np.float32(X+z*a),np.float32(Y+z*b),a,b,14.))*S*db[k]*(.6+.4*math.sin(4*tt+dph[k,3]))
            if i<.05: continue
            px,py=X*SC,Y*SC; xi,yi=int(px),int(py)
            if 3<xi<PW-4 and 3<yi<PH-4: q=np.exp(-((OXm+xi-px)**2+(OYm+yi-py)**2)/(.55+z/420))*i*62; out[yi-3:yi+4,xi-3:xi+4]+=q[...,None]*np.array((1.,.80,.50))
    out=np.where(out>190,190+(1-np.exp(-(out-190)/55))*62,out); o=P.copy(); o[Y0:Y0+PH,X0:X0+PW]=np.interp(np.clip(out,0,255),np.arange(0,2561)/2560.*255,GAM).round().astype(np.uint8); return o
sh_g=sh(np.clip(hl*1.5+rim*cyl,0,1))
if MODE=="p":
    check(frame,[0,3,6]); c=lambda x:frame(x)[Y0:Y0+PH,X0:X0+PW]; Tm=[0,1.8,2.8,4.0,5.2,6.4,7.6,8.8,9.8]; F_=[c(x) for x in Tm]; Image.fromarray(np.vstack([np.hstack([cv2.resize(f,(620,414),interpolation=cv2.INTER_AREA) for f in F_[i:i+3]]) for i in (0,3,6)])).save("z.png"); Image.fromarray(np.vstack([F_[4],np.hstack([cv2.resize(F_[j][90:430,390:650],(476,622),interpolation=cv2.INTER_CUBIC) for j in (0,5)])])).save("e.png")
if MODE=="r": run(frame,"cage.wav",OUT+".mp4",crf=6)

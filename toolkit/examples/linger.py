import sys; sys.path[:0]=["../toolkit"]
from base import *
# "Linger": a drop of water on the tip of the last leaf fills, stretches, pulls itself back, and finally lets go.
OUT="Penorga_Linger"; RAW="linger_raw.png"; X_,Y_=64,548; PW,PH=952,635; C0=(268.,60.); S=.952; GAM=.86
def page():
    im=Image.new("RGB",(W,H),(250,247,240)); d=ImageDraw.Draw(im); k=(30,29,28)
    d.text((540,206),"Linger",font=F("SemiBold",100),fill=k,anchor="ms",features=["-liga"])
    d.text((540,262),"LING-gur  \u00b7  verb",font=F("Bold",34),fill=(140,86,48),anchor="ms",features=["-liga"])
    for i,l in enumerate(["To stay a little longer because","you don\u2019t want to leave."]): d.text((540,348+i*64),l,font=F("Regular",52),fill=k,anchor="ms",features=["-liga"])
    a=Image.open("../toolkit/logo.png").getchannel("A").point([max(0,min(255,int((i-45)*255/190))) for i in range(256)]); a=a.crop(a.getbbox()); im.paste(Image.new("RGB",a.size,k),((W-a.width)//2,1240),a); return np.asarray(im).copy()
P=page()
raw=np.asarray(Image.open(RAW).convert("RGB"),np.float32); raw=255*(raw/255)**GAM
# the end of the twig is bent down a little so that its bud stays inside the picture
_y,_x=np.mgrid[0:1024,0:1536].astype(np.float32); _c=np.interp(_x[0],[0,770,850,940,985,1536],[104,104,100,95,92,92]).astype(np.float32); _d=56*sm(772,985,_x[0]); raw=cv2.remap(raw,_x,_y-(_d[None]*np.exp(-(np.clip(_y-_c[None]-14,0,None)/120)**2)).astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT); raw=np.clip(raw,0,255)
# ---- leaf cut out, clean dark plate behind it
m=((raw[...,0]-raw[...,2])>36).astype(np.uint8); _,l,st,_=cv2.connectedComponentsWithStats(m); m=(l==1+np.argmax(st[1:,4])).astype(np.uint8); m[:138,774:]=0
m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); hole=cv2.dilate(m,np.ones((15,15),np.uint8)); hole[:131]=0; m[:123]=0
pl=cv2.inpaint(raw.astype(np.uint8),hole,9,cv2.INPAINT_TELEA).astype(np.float32); soft=cv2.GaussianBlur(pl,(0,0),16); rng=np.random.default_rng(4)
src=raw[600:1000,300:1250]; gr=src-cv2.GaussianBlur(src,(0,0),12); g=np.tile(np.concatenate([gr,gr[::-1]],0),(2,2,1))[:1024,:1536]; h=cv2.GaussianBlur(hole.astype(np.float32),(0,0),5)[...,None]; h=np.clip(h*1.3,0,1); PL=pl*(1-h)+(soft+g)*h; PL[:128]=raw[:128]
LA=np.clip((cv2.GaussianBlur(m.astype(np.float32),(0,0),.9)-.38)/.5,0,1); inner=cv2.erode(m,np.ones((3,3),np.uint8)); inner[:200]=m[:200]; fill=cv2.inpaint(raw.astype(np.uint8),((cv2.dilate(m,np.ones((9,9),np.uint8))>0)&(inner==0)).astype(np.uint8),3,cv2.INPAINT_TELEA).astype(np.float32)
# ---- time: water, twig, leaf
B1,B2,TR=3.05,6.0,9.75; RB=20.; Rr=13.; vr=Rr**3; vb=RB**3
def vol(t):       # water at the tip
    v=vr+vb*float(sm(B1-.12,B1+.16,t))+vb*float(sm(B2-.12,B2+.16,t))+29000*float(sm(B1,9.3,t))+2400*float(sm(0,2.9,t)); return v
N=2400; dt=DUR/N; tt=np.arange(N+1)*dt; z=vz=e=ve=th=vt=0.; VM=vol(TR)
bead=lambda t,b:vb*float(sm(b-2.55,b-1.9,t))*(t<b)
for lp in range(5):
    Z=[];E_=[];TH=[]
    for i in range(N):
        t=tt[i]; Z.append(z);E_.append(e);TH.append(th); v=vol(t) if t<TR else vr
        ld=(v+bead(t,B1)+bead(t,B2)-vr)/VM; a=(TAU*1.05)**2*(15*ld-z)-2*.12*TAU*1.05*vz; vz+=a*dt; z+=vz*dt
        R=v**(1/3); w=TAU*min(4.2,1.25*(36/R)**1.2); tgt=.0
        k=0.
        for b,amp in ((B1,150),(B2,215)): k+=amp*7*math.exp(-((t-b-.06)/.07)**2)
        ae=w*w*(tgt-e)-2*(.13 if R>16 else .3)*w*ve+k-.35*a; ve+=ae*dt; e+=ve*dt
        if abs(t-TR)<dt/2: e,ve=9.,-60.
        at=(TAU*.8)**2*(.0011*(z-8)-th)-2*.09*TAU*.8*vt-.00016*a; vt+=at*dt; th+=vt*dt
Z.append(Z[0]);E_.append(E_[0]);TH.append(TH[0]); I=lambda A,t:float(np.interp(t%DUR,tt,A))
SAG=lambda t:7*float(sm(6.6,9.0,t)); LET=lambda t:max(0,(t-8.75)/(TR-8.75))**3*44 if t<TR else 0.
# ---- wind-free world: leaf placed by the twig
yy,xx=np.mgrid[0:PH,0:PW].astype(np.float32); PIV=((768-C0[0])*S,(124-C0[1])*S); TIP=((767-C0[0])*S,(563-C0[1])*S)
def place(t):
    z=I(Z,t); th=I(TH,t); c,s=math.cos(th),math.sin(th); f=lambda x,y:(PIV[0]+c*(x-PIV[0])-s*(y-PIV[1]),PIV[1]+z+s*(x-PIV[0])+c*(y-PIV[1])); return z,c,s,f
tw=np.interp(xx[0]/S+C0[0],[0,100,250,380,460,550,640,740,770,850,940,985,1536],[80,60,15,68,82,104,106,113,104,100,95,92,92]); tw=(tw-C0[1])*S; _q=(xx[0]-20)/(PIV[0]-20); bow=np.where(_q<1,np.clip(_q,0,1)**1.8,1+1.05*(_q-1))*(1-sm(692,790,xx[0]))
near=np.exp(-(np.abs(yy-tw[None]-4)/42)**2.6).astype(np.float32)
PAD=48; PLs=cv2.warpAffine(PL,np.array([[S,0,-C0[0]*S],[0,S,-C0[1]*S+PAD]],np.float32),(PW,PH+PAD),flags=cv2.INTER_AREA)
BACK=cv2.GaussianBlur(cv2.resize(raw,(PW,PH),interpolation=cv2.INTER_AREA),(0,0),4)   # what the drop sees
MID=np.array([(196,770),(300,766),(400,764.5),(500,766),(563,767)],np.float32)
# ---- water: a round body given row by row (half width r, centre c)
gn=cv2.GaussianBlur(rng.normal(0,1,(PH,PW)).astype(np.float32),(0,0),1.6); gn/=gn.std()
def prof(y,tipy,bul,neck):
    q=np.zeros_like(y)
    for yc,Ry,Rx,ku,kd in bul:
        x=1-((y-yc)/Ry)**2; k=kd+(ku-kd)*(1-sm(yc-.15*Ry,yc+.35*Ry,y)); q+=Rx*Rx*k*np.logaddexp(0,np.maximum(x/k,-60))*(1-sm(1.15,2.2,np.abs(y-yc)/Ry))
    if neck:
        a,nk,yc,Ry=neck; hh=(y-tipy)/(yc-tipy+1e-3); n=nk+(a-nk)*(1-sm(0,.75,hh)); n=np.where(y<tipy,a*np.clip((y-tipy+20)/20,0,1)**.8,n)*(1-sm(yc,yc+.8*Ry,y)); q+=n*n
    return np.sqrt(q)
def fit(V,mk,R):          # keep the amount of water honest while it stretches
    ys=np.arange(0,PH+80,1.)
    for _ in range(4):
        r=mk(ys,R); R*=(V/max(1.,.75*float((r*r).sum())))**(1/3)
    return R
def water(F,rf,cx,y0,y1,free,yref,k_env=1.,under=None):
    on=under is not None; under=F if under is None else under
    a,b=max(0,int(y0)),min(PH,int(y1)+1); 
    if b-a<2: return F
    yv=np.arange(a-1,b+1,dtype=np.float64); 
    r=rf(yv); rp=(rf(yv+.5)-rf(yv-.5))[1:-1]; r=r[1:-1]; yv=yv[1:-1]; x0,x1=max(0,int(cx-r.max()-4)),min(PW,int(cx+r.max()+5)); dx=np.arange(x0,x1)[None]-cx; r_=np.maximum(r,.01)[:,None]; rp=np.clip(rp,-30,30)[:,None]
    d=(r_-np.abs(dx))/np.sqrt(1+rp**2); al=np.clip(d+.5,0,1)*sm(.4,3.,r_); u=np.clip(dx/r_,-1,1); nz=np.sqrt(np.clip(1-u*u,0,1)); L=np.sqrt(1+rp**2); nx,ny,nz=u/L,-rp/L,nz/L; rho=np.sqrt(np.clip(1-nz*nz,0,1)); sl=(slice(a,b),slice(x0,x1)); gx,gy=np.meshgrid(np.arange(x0,x1),yv)
    R=r.max(); f=np.float32
    # through it: the leaf behind, magnified; below the leaf the whole wood, small and upside down
    th=cv2.remap(under.astype(f),(gx-nx*R*.42).astype(f),(gy-ny*R*.42).astype(f),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    k=(.45+1.0*rho**3)*330; env=cv2.remap(BACK,np.clip(cx-nx*k*1.25+20,0,PW-1).astype(f),np.clip(330-ny*k,0,PH-1).astype(f),cv2.INTER_LINEAR)
    env=env*1.75+np.array((13,20,22)); fr=free(gy)[...,None]; c=th*(1.16 if on else 1.04)*(1-fr)+env*fr
    c*=(1-(.26 if on else .34)*(.35+.65*(1 if on else fr[...,0]))*np.exp(-((rho-.90)/.07)**2))[...,None]                                   # the dark ring just inside the edge
    c+=np.array((255,196,104))*((.46 if on else .40)*np.exp(-(((nx-.34)/.34)**2+((ny-.62)/.26)**2))*(nz>0))[...,None]*(.55+.45*fr)*k_env      # gold gathered at the bottom
    lit=np.clip(.55-.45*nx-.35*ny,0,1); fre=(.03+.97*(1-nz)**4)*(.55 if on else .45+.55*fr[...,0]); c=c*(1-.62*fre[...,None])+np.array((182,200,204))*(fre*lit*.62)[...,None]
    n=gn[sl]; hl=np.exp(-(((nx+.44)/.15)**2+((ny+.40)/.24)**2)**1.6); hl2=.5*np.exp(-(((nx-.60)/.07)**2+((ny-.05)/.30)**2)**1.4)*fr[...,0]
    c=c*(1+.035*n[...,None]); h_=np.clip(hl*(.93+.05*n)+hl2*.5,0,1)[...,None]; c=c*(1-h_)+np.array((246,248,240))*h_
    A=al[...,None]; F[sl]=F[sl]*(1-A)+np.clip(c,0,255)*A; return F
def shade(F,x,y,rx,ry,k):       # soft shadow a bead throws on the leaf, light from upper left
    a,b,c,d=max(0,int(y-3*ry)),int(y+3*ry),max(0,int(x-3*rx)),int(x+3*rx); g=np.exp(-(((xx[a:b,c:d]-x-rx*.22)/(rx*1.12))**2+((yy[a:b,c:d]-y-ry*.25)/(ry*1.10))**2)**2)*k; F[a:b,c:d]*=(1-g)[...,None]*np.array((1,.98,.96),np.float32)+(g[...,None]*np.array((0,.02,.04),np.float32)); return F
ZERO=lambda y:np.zeros_like(y); 
def bump(F,x,y,rx,ry): U=F.copy(); F=shade(F,x,y,rx,ry,.42); rf=lambda v:rx*np.sqrt(np.clip(1-((v-y)/np.where(v<y,ry*1.25,ry))**2,0,1)); return water(F,rf,x,y-ry*1.3,y+ry+1,ZERO,y,.9,U)
DEW=[(706,300,5.2),(722,322,2.6),(818,286,3.4),(832,368,6.0),(812,384,2.8),(700,398,3.6),(735,452,4.4),(800,448,2.6),(748,246,3.0),(792,232,2.4)]
# the still beads belong to the leaf, so they are painted onto it once
lf=cv2.warpAffine(np.dstack([fill,LA*255]),np.array([[S,0,-C0[0]*S],[0,S,-C0[1]*S]],np.float32),(PW,PH),flags=cv2.INTER_AREA); LR=lf[...,:3].copy(); LAa=lf[...,3:]/255
for x,y,r in DEW: LR=bump(LR,(x-C0[0])*S,(y-C0[1])*S,r,r*1.12)
def pend(F,t,tx,ty):
    if t<TR: V=vol(t); ee=I(E_,t)+SAG(t); let=LET(t)
    else: V=vr; ee=I(E_,t); let=0.
    R0=V**(1/3); res=float(sm(8.9,TR,t)) if t<TR else 0.; pin=max(0,1-(max(0,ee)/52+let/44)*1.0) if t<TR else 1.
    if t<TR and let>0: pin=max(0,1-max(0,ee)/52-let/44*(1-max(0,ee)/52))
    ycf=lambda R:ty+.78*R-3+ee+let; a=lambda R:.20*R+3.2
    def mk(y,R):
        yc=ycf(R0); st=(ee+let)/R0; Ry=R*(1+.22*np.clip(st,-.5,1)); b=[(yc,Ry,R,.20+.10*max(0,min(1,st)),.006)]
        if res>0: rr=Rr*.86*res; b.append((ty+.62*Rr*.86,Rr*.9,rr*.92,.45,.45-.40*res**3))
        return prof(y,ty,b,(a(R0)*(1-.3*res),.62*a(R0)*pin**1.2,yc,Ry))
    R=fit(V,mk,R0); yc=ycf(R0); return water(F,lambda y:mk(y,R),tx,ty-22,yc+R*1.5+6,lambda y:sm(ty-6,ty+R0*.55,y),ty),yc,R
YR=None
def frame1(t,part=0):
    global YR
    z,c,s,f=place(t); F_=cv2.remap(PLs,xx,(yy+PAD-z*bow[None]*near).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    M=np.array([[c,-s,PIV[0]-c*PIV[0]+s*PIV[1]],[s,c,PIV[1]+z-s*PIV[0]-c*PIV[1]]],np.float32); wl=cv2.warpAffine(np.dstack([LR*LAa,LAa]).astype(np.float32),M,(PW,PH),flags=cv2.INTER_CUBIC); al=np.clip(wl[...,3:],0,1); F_=F_*(1-al)+np.clip(wl[...,:3],0,255)
    # beads that run down the vein
    for b in (B1,B2):
        if b-2.55<t<b+.02:
            g=float(sm(b-2.55,b-1.7,t)); u=max(0,min(1,(t-(b-1.95))/1.95)); u=.14*u+.86*u**2.3; Y=196+16+(556-212)*u; X=np.interp(Y,MID[:,0],MID[:,1]); x,y=f((X-C0[0])*S,(Y-C0[1])*S); v=min(1,2.3*u); lv=1-float(sm(b-.10,b+.02,t)); r=RB*.80*g*(.35+.65*lv)
            if r>1: F_=bump(F_,x,y,r*(1-.10*v),r*(1.12+.22*v))
    tx,ty=f(*TIP); return F_,tx,ty
def fallen(F_,t):
    u=t-TR
    if not 0<=u<.75: return F_
    y=FY+FV*u+.5*1500*u*u; q=.30*math.exp(-4.5*u)*math.cos(TAU*4.2*u); Ry,Rx=FR*(1+q),FR/math.sqrt(1+q); tl=math.exp(-u/.05); 
    if y-2*Ry>PH: return F_
    rf=lambda v:prof(v,y-Ry-26*tl,[(y,Ry,Rx,.10+.22*tl,.006)],None); return water(F_,rf,FX,y-Ry*1.9,y+Ry*1.3,lambda v:np.ones_like(v),y)
z_,c_,s_,f_=place(TR-1e-4); FX,ty_=f_(*TIP); _,FY,FR=pend(np.zeros((PH,PW,3),np.float32),TR-1e-4,FX,ty_); _,y2,_=pend(np.zeros((PH,PW,3),np.float32),TR-.0101,FX,f_(*TIP)[1]); FV=(FY-y2)/.01; FR=(max(1,vol(TR)-vr))**(1/3)*.985
def frame(t):
    t=t%DUR; F_,tx,ty=frame1(t); F_,_,_=pend(F_,t,tx,ty)
    if TR<=t<TR+.8: F_=sum(fallen(F_.copy(),t+k/FPS*.55) for k in (0,.2,.4,.6,.8,1.))/6
    O=P.copy(); O[Y_:Y_+PH,X_:X_+PW]=np.clip(F_+.5,0,255).astype(np.uint8); return O
if __name__=="__main__":
    if sys.argv[1]=="p":
        print("fall",FY,FV,FR,"z",[round(I(Z,x),1) for x in range(12)],"e",[round(I(E_,2.9+x/10),1) for x in range(12)],[round(I(E_,5.9+x/10),1) for x in range(24)],[round(I(E_,9.7+x/20),1) for x in range(12)]); check(frame,[0,5,9]); T=[0,1.6,2.8,3.2,3.5,5.6,6.3,6.6,8.6,9.4,9.7,9.8,9.9,10.0,10.2]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[548:1183,340:740],(400,635)) for x in T[i:i+5]]) for i in range(0,15,5)])).save("z.png"); Image.fromarray(frame(8.6)).save("still.png")
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[a:a+240,410:670],None,fx=2.6,fy=2.6,interpolation=cv2.INTER_CUBIC) for x,a in q]) for q in (((2.6,900),(6.25,930),(8.6,930)),((9.7,940),(9.85,940),(.8,555)))])).save("e.png")
    else: run(frame,"linger.wav",OUT+".mp4")

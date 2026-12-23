import sys; sys.path.insert(0,"../toolkit")
from base import *
from scipy.optimize import least_squares
raw=np.asarray(Image.open("ele_raw.png").convert("RGB"),np.float32); PAP=np.median(raw[:60].reshape(-1,3),axis=0)
def soft(spr,n,lo,hi):
    """take the paper colour out of a sprite's rim so it can overlap other paint without a halo"""
    m=(spr[...,3]>128).astype(np.uint8); inn=cv2.GaussianBlur(cv2.erode(m,np.ones((n,n),np.uint8)).astype(np.float32),(0,0),1.5)
    d=np.abs(spr[...,:3]-PAP).max(2); a=np.maximum(np.clip((d-lo)/(hi-lo),0,1),inn); c=np.clip(PAP+(spr[...,:3]-PAP)/np.maximum(a,.35)[...,None],0,255)
    return np.dstack([c,np.minimum(spr[...,3],a*255)]).astype(np.float32)
EX0,EY0=40,100; DX0,DY0=1180,560
E=soft(cutout(raw,(40,930,100,900),18),5,6,40); D=soft(cutout(raw,(1180,1470,560,890),14,holes=[(1337,830)]),13,8,48)
ey,ex=np.mgrid[0:800,0:890].astype(np.float32); ex+=EX0; ey+=EY0
# split: trunk, tail, the rest
tk=sm(404,413,ey)*sm(-1.2,1.2,ex-np.where(ey>453,760,np.minimum(797+(ey-415)*.5,810.5)))
TR=E.copy(); TR[...,3]*=tk
tl=(ex<118+(ey-430)*.03)*sm(428,431,ey)*(ey<720); TA=E.copy(); TA[...,3]*=tl
BO=E.copy(); BO[...,3]*=(1-tl)*(1-(tk>.02)*sm(412,421,ey)*(ex>835))*(1-tk*sm(425,440,ey))*(1-sm(807,809.5,ex)*sm(436,441,ey))
B=quote_poster(["\u201cThere is no charm equal","to tenderness of heart.\u201d"],"Jane Austen",y=315)
K=.78; GND=1222.; OX=96.                        # elephant: screen = OX+K*x , GND+K*(y-862)
KD=.47; DFX=872.                                # duckling's feet
rm=lambda q,u,v:cv2.remap(q,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
yy0,xx0=np.mgrid[0:H,0:W].astype(np.float32)
def shade(F,cx,w,g,h=7.,dy=1.):
    y0,y1=int(GND-34),int(GND+34); s=np.exp(-(np.abs((xx0[y0:y1]-cx)/w)**2.6+((yy0[y0:y1]-GND-dy)/h)**2))*g
    F[y0:y1]*=1-s[...,None]*np.array((.62,.68,.78),np.float32)
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
def ring(t,a,A,tau,w): return A*math.exp(-(t-a)/tau)*math.sin(w*(t-a)) if t>=a else 0.
TOUCH,LET=4.25,9.05                             # caught, and awake again
def hold(t): return float(sm(TOUCH-.02,TOUCH+.25,t)*(1-sm(LET-.1,LET+.35,t)))
breath=lambda t:math.sin(TAU*4*(t-.6)/DUR)
# ---- spine warp shared by the trunk and the duckling
def spine(P0,th,L):
    n=len(th); ds=L/(n-1); m=(th[1:]+th[:-1])/2     # th: 0 = down, positive = towards the right
    return P0[0]+np.r_[0,np.cumsum(np.sin(m))*ds],P0[1]+np.r_[0,np.cumsum(np.cos(m))*ds]
def field(x,y,th,L,box):
    x0,x1,y0,y1=box; q=3; gx,gy=np.meshgrid(np.arange(x0,x1+q,q,dtype=np.float32),np.arange(y0,y1+q,q,dtype=np.float32))
    i=((gx[...,None]-x[::2])**2+(gy[...,None]-y[::2])**2).argmin(-1)*2; tx,ty=np.sin(th)[i],np.cos(th)[i]; rx,ry=gx-x[i],gy-y[i]
    S=i*L/(len(th)-1)+rx*tx+ry*ty; N=rx*ty-ry*tx      # along, and to the right when hanging down
    up=lambda a:cv2.warpAffine(a.astype(np.float32),np.array([[q,0,0],[0,q,0]],np.float32),(x1-x0,y1-y0),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return up(S),up(N)
# ---- elephant's head: turns a little about the neck, taking the trunk with it
PIV=np.array([655.,300.])
def head(t): return math.radians(key(t,[(0,0),(1.7,0),(2.3,1.5),(4.2,11),(9.3,11),(11.4,0),(12,0)])+.35*breath(t)*(1-.5*hold(t))+ring(t,TOUCH,.5,.35,9)*(t<LET))
def scr(p): return np.array([OX+K*p[0],GND+K*(p[1]-862)])
def base_pt(a,p=(850.,404.)):
    d=np.array(p)-PIV; c,s=math.cos(a),math.sin(a); return scr(PIV+np.array([c*d[0]-s*d[1],s*d[0]+c*d[1]]))
# ---- the duckling
V=np.linspace(0,1,121); LD=262.*KD
def duck(t):
    tip=key(t,[(0,0),(2.35,0),(3.2,5),(4.22,23.5),(4.75,19),(9.0,19),(9.6,-3),(10.0,0),(12,0)])
    nod=key(t,[(0,-9),(.15,-9),(1.40,19),(1.70,-5),(2.05,0),(2.5,3),(3.6,17),(4.25,15),(4.7,3),(8.8,3),(9.5,-6),(9.95,2),(10.75,1),(11.4,-9),(12,-9)])
    b=breath(t)*hold(t); tip+=.9*b+ring(t,TOUCH,1.9,.34,9)*(t<LET); nod-=.8*b
    sh=pulse(t,9.95,10.2,10.5,10.85)*math.sin(TAU*4.5*t)
    th=np.radians(180)+np.radians(tip)*sm(.10,.34,V)+np.radians(nod)*sm(.52,.80,V)+np.radians(7*sh)*np.sin(TAU*np.clip((V-.12)/.88,0,1))
    x,y=spine((DFX,GND-3),th,LD*(1+.008*breath(t))); return x,y,th,tip,nod,sh
SX,SY=1325.,858.                                 # duckling's axis in the painting: up from the feet
def dpt(t,p):                                    # where a painted point of the duckling is on screen
    x,y,th,*_=duck(t); s=(SY-p[1])*KD; n=(p[0]-SX)*KD; v=np.clip(s/LD,0,1)*120; i=int(round(v)); a=th[i]; e=s-i*LD/120
    return np.array([x[i]+e*math.sin(a)-n*math.cos(a),y[i]+e*math.cos(a)+n*math.sin(a)])
dy_,dx_=np.mgrid[0:330,0:290].astype(np.float32); dx_+=DX0; dy_+=DY0
EYE=(1272.,630.6); _m=np.zeros((330,290),np.uint8); cv2.circle(_m,(92,71),10,255,-1)
LIDD=cv2.inpaint(D[...,:3].astype(np.uint8),_m,7,cv2.INPAINT_TELEA).astype(np.float32); LIDD[56:86,76:108]*=(1-.05*_m[56:86,76:108,None]/255.)
def dspr(t):
    e=key(t,[(0,.06),(.25,.06),(1.25,1),(1.46,1),(1.62,.05),(2.0,.12),(2.9,.62),(3.7,1),(8.85,1),(9.25,.0),(10.0,0),(10.16,1),(10.5,1),(10.8,.06),(12,.06)])
    s=D.copy(); X,Y=dx_-EYE[0],dy_-EYE[1]; r=np.hypot(X,Y); disc=1-sm(7.6,9.4,r); cut=-8.5+17*e+.0*X; lid=disc*(1-sm(-.8,.8,Y-cut+.03*X*X*(1-e)-.05*X*X*e))
    s[...,:3]=s[...,:3]*(1-lid[...,None])+LIDD*lid[...,None]
    ln=np.exp(-((Y-(cut-.6-.03*X*X*(1-e)+(.05*X*X-3.6 if 0 else 0)))/1.0)**2)*(1-sm(6.6,8.4,np.abs(X)))*sm(.05,.3,e)*(1-sm(.75,.95,e))
    lc=np.exp(-((Y-(4.6-.062*X*X))/1.15)**2)*(1-sm(6.8,9.,np.abs(X)))*sm(.8,1,e)     # shut: one soft curved lash line
    ln=np.clip(ln*.8+lc*.85,0,1)[...,None]; s[...,:3]=s[...,:3]*(1-ln)+np.array((92,62,34),np.float32)*ln
    return s
def draw_duck(F,t):
    x,y,th,tip,nod,sh=duck(t); sv=pulse(t,9.95,10.2,10.5,10.85); bx=(740,980,1040,1240); S,N=field(x,y,th,LD,bx); v=np.clip(S/LD,0,1)
    puff=1+(.012+.020*hold(t))*breath(t)*np.sin(np.pi*np.clip((v-.12)/.62,0,1))+.05*sv*np.sin(np.pi*v)+.03*hold(t)*np.sin(np.pi*np.clip((v-.12)/.62,0,1))
    q=dspr(t); al=q[...,3:]/255; q=cv2.resize(np.dstack([q[...,:3]*al,q[...,3:]]),(145,165),interpolation=cv2.INTER_AREA)   # half size first, so small feathers stay smooth
    q=rm(q,(SX-N/puff/KD-DX0+.5)/2-.5,(SY-S/KD-DY0+.5)/2-.5); q[...,:3]/=np.maximum(q[...,3:]/255,1e-3); over(F,q,bx[0],bx[2])
# ---- the trunk
LT=376.*K; U=np.linspace(0,1,141)
CH=(1266.,672.)                                 # under the duckling's chin, where the trunk goes
def tth(a,b0,b1,b2): return a*-1+np.radians(b0)*sm(.05,.40,U)+np.radians(b1)*sm(.25,.85,U)+np.radians(b2)*sm(.66,1.,U)
AT=128                                           # this point of the trunk carries the chin
def tpose(t,b,L): a=head(t); P=base_pt(a); th=tth(a,*b); x,y=spine(P,th,L); return x,y,th
def solve(t):
    c=dpt(t,CH); b=np.array([18.,70.]); 
    def f(z): x,y,th=tpose(t,(z[0],z[1],HB2),LT*HL); w=18*K; return np.array([x[AT]+w*math.cos(th[AT]),y[AT]-w*math.sin(th[AT])])-c+np.array([HDX,HDY])
    o=least_squares(lambda z:np.r_[f(z),.004*(z-b)],b,bounds=([-10,-20],[80,140])); return o.x,np.abs(f(o.x)).max()
HB2,HL,HDX,HDY=55.,1.16,0.,0.
def cover(t): return key(t,[(0,0),(2.35,0),(4.12,1),(9.35,1),(11.3,0),(12,0)])
def trunk(t):
    c=cover(t); p=TAU*t/DUR; rest=np.array([1.6*math.sin(2*p)+2.2*pulse(t,.9,1.4,1.7,2.3),3.0*math.sin(2*p-.7),4*math.sin(2*p-1.4)+6])
    tt=min(max(t,TOUCH+.02),LET-.15); h=np.array([*solve(tt)[0],HB2])
    # on the way it dips low and curls late, on the way back it trails
    wav=math.sin(math.pi*c)*(1 if t<6 else .8); lag=np.array([-3*wav,-16*wav*(1 if t<6 else .2),(-26 if t<6 else 30)*wav])
    b=rest*(1-c)+h*c+lag; return tpose(t,b,LT*(1+(HL-1)*c))
def draw_trunk(F,t):
    x,y,th=trunk(t); L=LT*(1+(HL-1)*cover(t)); bx=(620,960,840,1240); S,N=field(x,y,th,L,bx); S=S-(L-LT)*np.clip((S/L-.07)/.93,0,1)
    u,v=850+N/K,404+S/K; q=rm(TR,u-EX0,v-EY0); q[...,3]*=(v>403.5); over(F,q,bx[0],bx[2])
# ---- the rest of the elephant
BY0=630
yb,xb=np.mgrid[BY0:1250,60:840].astype(np.float32); BU,BV=(xb-OX)/K,(yb-GND)/K+862
def espr(t):
    c=key(t,[(0,.18),(2.0,.05),(2.5,.05),(4.8,.52),(9.0,.52),(10.2,.18),(12,.18)]); c=max(c,pulse(t,1.72,1.82,1.86,1.98),pulse(t,6.55,6.75,6.9,7.15))
    s=BO.copy(); y0,y1,x0,x1=200,260,740,810; X,Y=ex[y0:y1,x0:x1]-809.5,ey[y0:y1,x0:x1]-325.
    q=s[y0:y1,x0:x1,:3]; up=-12.+.028*X*X-.10*X; lo=12.5-.04*X*X; cut=up+(lo-up)*c
    ins=sm(-1.2,.6,Y-up)*(1-sm(-.5,1.2,Y-lo))*(1-sm(14.,16.5,np.abs(X))); lid=ins*(1-sm(-.7,.7,Y-cut)); g=.5+.5*np.clip((Y-up)/np.maximum(cut-up,1),0,1)
    q=q*(1-lid[...,None])+LIDE[y0:y1,x0:x1]*(1.04-.12*g[...,None])*lid[...,None]
    ln=(np.exp(-((Y-cut)/1.15)**2)*(1-sm(12.5,16,np.abs(X)))*sm(.03,.12,c)*.8)[...,None]; s[y0:y1,x0:x1,:3]=q*(1-ln)+np.array((74,58,54),np.float32)*ln; return s
_m=np.zeros((800,890),np.uint8); cv2.ellipse(_m,(770,225),(23,19),0,0,360,255,-1)
LIDE=cv2.inpaint(cv2.GaussianBlur(BO[...,:3],(0,0),1).astype(np.uint8),_m,9,cv2.INPAINT_TELEA).astype(np.float32); _g=raw[230:270,740:790]; _g=_g-cv2.GaussianBlur(_g,(0,0),5); LIDE[205:245,745:795]+=_g*.8
def ear(t): p=TAU*t/DUR; return 9*math.sin(3*p-.4)*(1-.35*hold(t))+ring(t,1.62,9,.45,10)*(1-float(sm(3,3.6,t)))
def draw_body(F,t):
    a=head(t); w=sm(600,790,BU-.25*(BV-300))*(1-sm(500,560,BV)); 
    u,v=BU-PIV[0],BV-PIV[1]; aa=-a*w; c,s=np.cos(aa),np.sin(aa); u,v=c*u-s*v+PIV[0],s*u+c*v+PIV[1]
    e=np.clip((722-u)/205,0,1)**1.3*(1-sm(0,95,np.maximum(0,515-u)))*sm(120,235,v)*(1-sm(455,530,v)); A=ear(t); u=u-A*e; v=v+.25*A*e
    br=breath(t); v=v+2.4*br*np.exp(-(((u-330)/190)**2+((v-215)/95)**2)); v=v-3.0*br*np.exp(-(((u-400)/110)**2+((v-590)/60)**2))
    tb=np.clip((v-430)/270,0,None); p=TAU*t/DUR; sw=(9*np.sin(3*p-1.4*tb)-5)*tb**1.4+5*tb**1.4
    over(F,rm(TA,u+sw-EX0,v-EY0),60,BY0); over(F,rm(espr(t),u-EX0,v-EY0),60,BY0)
BGD=B.copy()
for cx,w,g in ((168,60,.42),(312,58,.36),(574,56,.42),(672,46,.34)): shade(BGD,OX+K*cx,w,g,9.,4. if cx in (168,574) else -2.)
def frame(t):
    t=t%DUR; F=BGD.copy(); lean=(duck(t)[3])/19; shade(F,DFX-2-6*lean,25+7*max(0,lean),.34,4.5)
    draw_body(F,t); draw_trunk(F,t); draw_duck(F,t); return np.clip(F,0,255).astype(np.uint8)
if __name__=="__main__":
    if sys.argv[1]=="p":
        print("chin",dpt(6,CH),base_pt(head(6)),LT*HL); print("chin error",[round(solve(x)[1],3) for x in (4.3,5,6.5,8,8.9)],solve(6)[0],"bend",trunk(6)[2][-1]*57.3)
        check(frame,[.2,1.4,6.0]); T=[1.4,1.65,2.6,3.0,3.4,3.7,4.0,4.27,4.6,7,9.1,9.5,10.0,10.4,11,11.6]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[670:1250,60:1040],(490,290),interpolation=cv2.INTER_AREA) for x in T[i:i+4]]) for i in range(0,16,4)])).save("z.png")
        Image.fromarray(frame(6)[830:1250,500:1040]).resize((1620,1260),Image.LANCZOS).save("e.png")
    else: run(frame,"ele.wav","tenderness-elephant.mp4")

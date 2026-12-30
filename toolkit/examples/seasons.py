import sys
MODE=sys.argv[1] if len(sys.argv)>1 else ""
exec(open("room.py").read().split('if __name__=="__main__":')[0])
OUT="Penorga_Four_Seasons"
def one_sheet():
    im=raw.astype(np.float32).copy(); yy1,xx1=np.mgrid[0:1024,0:1536].astype(np.float32); m1=lambda pts,s:cv2.GaussianBlur(cv2.fillPoly(np.zeros((1024,1536),np.float32),[np.array(pts,np.int32)],1.),(0,0),s)[...,None]
    a=m1([(219,574),(370,505),(549,524),(549,551),(420,625),(217,598)],1.6); w=np.clip((591-(xx1-227)*.143-yy1)/6+.5,0,1)[...,None]; fill=np.roll(im,25,0)*w+np.roll(im,-32,0)*(1-w); im=im*(1-a)+fill*a
    q0=np.float32([(226,574),(418,598.5),(541,529),(371,511)]); q1=q0+np.float32((1,17)); M=cv2.getPerspectiveTransform(q0,q1)
    top=cv2.warpPerspective(raw.astype(np.float32),M,(1536,1024),flags=cv2.INTER_CUBIC); sh=m1((q1+(3,5)).round(),2.6); im=im*(1-.62*sh); k=m1(np.round(q1),.7); im=im*(1-k)+top*k; return cv2.resize(im,(PW,PH),interpolation=cv2.INTER_AREA),q1
IM,Q1=one_sheet(); STK=mask(Q1,.6); TOPP=STK
sea=np.asarray(Image.open("seasons_raw.png").convert("RGB")).astype(np.float32)
def view(k):      # the same meadow behind the same door
    p=sea[169:825,k*384+5:(k+1)*384-5]; h=int(round((585-51)*SC))+2; w=int(round((1373-1061)*SC))+2; v=cv2.resize(p,(w,h),interpolation=cv2.INTER_AREA); g=v.mean(2,keepdims=True); v=g+(v-g)*(.84,.80,.80,.95)[k]; y0,x0=int(51*SC),int(1061*SC); return cv2.copyMakeBorder(v,y0,PH-y0-h,x0,PW-x0-w,cv2.BORDER_REFLECT)
VW=[view(k) for k in range(4)]
#        sun   direction    sunlight colour      room light, colour          outside
SE=[dict(S=.62,a=.62,b=.36,sun=(1.12,.95,.66),amb=.86,tint=(.95,1.0,1.02),out=.88),
    dict(S=1.0,a=.78,b=.44,sun=(1.16,.90,.58),amb=.98,tint=(1.06,1.0,.92),out=.95),
    dict(S=.80,a=.92,b=.30,sun=(1.28,.76,.38),amb=.84,tint=(1.10,.97,.84),out=.92),
    dict(S=.0,a=.92,b=.30,sun=(.80,.92,1.12),amb=.74,tint=(.84,.97,1.20),out=.86)]
def light(img,q,S=None):
    S=q["S"] if S is None else S; a,b=q["a"],q["b"]; sc=np.array(q["sun"],np.float32); LF=beam(PF,a,b)*FLOOR; LD=beam(PD,a,b)*DESK; am=q["amb"]*(1+.22*near*(.6+.4*S)+.12*LW*S); out=img*am[...,None]*np.array(q["tint"],np.float32)
    gl=(LF*(2.35-.75*FN)+LD*(2.3-1.9*STK+.22*TOPP))*S; out+=img*gl[...,None]*sc+((LF*9+LD*9*(1-STK))*S)[...,None]*sc; v=air(a,b)*S; out+=(v*95)[...,None]*sc
    cold=q.get("cold",0.); 
    if cold: out+=((FLOOR*np.exp(-np.hypot((sx-1210)/330,(sy-600)/170)**2))*cold*26)[...,None]*sc
    return out*(1-D3)+img*D3*q["out"]
SE[3]["cold"]=1.
def page(out):
    out=np.where(out>176,176+(1-np.exp(-(out-176)/70))*74,out); o=P.copy(); o[Y0:Y0+PH,X0:X0+PW]=np.interp(np.clip(out,0,255),np.arange(0,2561)/2560.*255,GAM).round().astype(np.uint8); return o
r=np.random.default_rng(12)
def noise(sig,k,ax=1.):
    z=cv2.GaussianBlur(np.random.default_rng(k).normal(0,1,(PH,PW)).astype(np.float32),(0,0),sigmaX=sig*ax,sigmaY=sig); return np.argsort(np.argsort(z.ravel()[::7])).size and np.clip(z/z.std()*.22+.5,0,1)
PX=lambda x,y:((1061+(x-5)/374*312)*SC,(51+(y-169)/656*534)*SC)        # from the season paintings to the page
tx,ty=PX(272,402); crown=np.clip(1.35-np.hypot((xx-tx)/47,(yy-ty)/46),0,1); crown=np.clip(crown*2.2,0,1); hz=PX(0,497)[1]; ground=np.clip((yy-hz)/3+.5,0,1); skyw=(1-ground)*(1-crown)
gn=np.clip(.55*noise(9,1,2.2)+.45*noise(3,2,1.6),0,1); cn=np.clip(.45*noise(5,3)+.55*noise(1.7,4),0,1); far=np.clip((yy-hz)/(PH*.27),0,1)
gs=VW[2].mean(2); gs=gs-bl(gs,4); gs=np.clip(gs/gs[60:340,662:848].std()*.5,-1,1); gw=np.clip(.50*noise(11,21,2.4)+.30*noise(3.2,22,1.8)+.20*noise(.9,23,1.5)-.10*gs,0,1)
def when(t,g0,g1,c0,c1,s0,s1,soft=.30,bias=0.,g=None):      # every patch of ground, every clump of leaves and the sky have their own moment
    G=sm(0,1,(t-g0-(g1-g0)*(1-soft)*np.clip((gn if g is None else g)+bias*(far-.5),0,1))/((g1-g0)*soft)); K=sm(0,1,(t-c0-(c1-c0)*(1-soft)*cn)/((c1-c0)*soft)); S_=float(sm(s0,s1,t)); return (G*ground*(1-crown*(yy<hz+3))+K*crown*(yy<hz+3)+S_*np.clip(1-ground-crown*(yy<hz+3),0,1))[...,None].astype(np.float32)
TR=[(2.1,3.7,2.1,3.5,2.2,3.5),(4.8,6.4,4.7,6.3,5.0,6.2),(8.3,9.7,7.6,9.1,7.7,9.1),(10.5,11.75,10.7,11.8,10.6,11.7)]
def lerp(a,b,w): return {k:(np.array(a[k],np.float32)*(1-w)+np.array(b[k],np.float32)*w if isinstance(a[k],tuple) or isinstance(a[k],np.ndarray) else a[k]*(1-w)+b[k]*w) for k in a}
for q_ in SE: q_.setdefault("cold",0.)
CT=[0.,4.2,7.1,10.]
def sway(im,t,k):
    tt=TAU*t/DUR; amp=(1.,1.35,1.2,0.)[k]; d=amp*gr*(1-.6*crown)*(2.4*np.sin(sx/21-5*tt+sy/33)+1.5*np.sin(sx/9.5-9*tt+sy/14)+1.4*(1+np.sin(sx/70-3*tt)))*.55
    d=d+crown*np.clip((hz-6-yy)/60,0,1)*(.75*np.sin(xx/9-6*tt)+.55*np.sin(xx/4-11*tt+yy/7))*(1,1,1,.35)[k]+(t-CT[k] if k else ((t+6)%DUR-6))*1.7*skyw*np.clip((hz-24-yy)/60,0,1); return cv2.remap(im,xx-d,yy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
door_x0,door_x1=1064*SC,1370*SC; dy0,dy1=54*SC,580*SC
def dot(out,X,Y,s,c,o,ang=0,asp=1.,leaf=False):
    xi,yi=int(round(X)),int(round(Y)); n=int(s*2.4)+2
    if not(n<xi<PW-n and n<yi<PH-n): return
    oy,ox=np.mgrid[-n:n+1,-n:n+1].astype(np.float32); ox+=xi-X; oy+=yi-Y; u=ox*math.cos(ang)+oy*math.sin(ang); v=-ox*math.sin(ang)+oy*math.cos(ang); a=((np.clip(max(asp,.12)*s*.62*(1-(u/(s*1.15))**2)-np.abs(v)+.45,0,1)*(np.abs(u)<s*1.15) if leaf else np.exp(-(u*u+v*v)/(1.1*s*s+.12))*min(1,s*1.4))*o)[...,None]*D3[yi-n:yi+n+1,xi-n:xi+n+1]; R=out[yi-n:yi+n+1,xi-n:xi+n+1]; R[:]=R*(1-a)+np.array(c)*a
LEAF=[(r.uniform(7.2,8.4),tx+r.normal(0,19),ty+r.normal(0,17),r.uniform(1.2,1.9),r.uniform(.6,1.05),r.uniform(0,TAU),0) for _ in range(120)]+[(r.uniform(6.2,7.9),door_x0-r.uniform(0,110),r.uniform(dy0-40,dy0+130),r.uniform(1.2,1.7),r.uniform(2.2,3.8),r.uniform(0,TAU),1) for _ in range(34)]
LC=[(168,72,24),(142,54,20),(184,104,36),(120,60,28)]
FL=[(r.uniform(0,1),r.uniform(0,1),z,r.uniform(0,TAU)) for z in r.uniform(0,1,420)]
sillm=mask([(1064,574),(1371,579),(1371,585),(1064,581)],.5)
def frame(t):
    t=t%DUR; W=[float(sm(a[0]+.1,a[1]-.05,t)) for a in TR]; k=0 if t<TR[0][0] else 1 if t<TR[1][0] else 2 if t<TR[2][2] else 3 if t<TR[3][0] else 4
    now=lambda j:sway(VW[j%4],t,j%4)*SE[j%4]["out"]
    if t<min(TR[0]): img=now(0)
    elif t<max(TR[0]): w=when(t,*TR[0]); img=now(0)*(1-w)+now(1)*w
    elif t<min(TR[1]): img=now(1)
    elif t<max(TR[1]): w=when(t,*TR[1]); img=now(1)*(1-w)+now(2)*w
    elif t<min(TR[2]): img=now(2)
    elif t<max(TR[2]): w=when(t,*TR[2],soft=.13,bias=-.35,g=gw); img=now(2)*(1-w)+now(3)*w
    elif t<min(TR[3]): img=now(3)
    elif t<max(TR[3]): w=when(t,*TR[3],soft=.13,bias=.35,g=gw); img=now(3)*(1-w)+now(0)*w
    else: img=now(0)
    q=SE[0]
    for j,wj in enumerate(W): q=lerp(q,SE[(j+1)%4],wj)
    # the sun keeps moving; it goes back to its first place while winter hides it
    a_=.50+.46*float(np.clip(t/8.6,0,1)); back=float(sm(9.2,10.5,t)); q["a"]=a_*(1-back)+.34*back+(.16*float(np.clip((t-10.5)/1.5,0,1)) if t>10.5 else 0); q["b"]=.36+.07*math.sin(TAU*t/DUR-.6)
    q["S"]=SE[0]["S"]*(1-W[0])+W[0]*(1-W[1])*SE[1]["S"]+W[1]*(1-float(sm(7.7,9.0,t)))*SE[2]["S"]+float(sm(10.55,12.0,t))*SE[0]["S"]; q["out"]=1.
    snow=float(sm(8.2,9.1,t)*(1-sm(10.3,11.2,t))); room=IM*(1-D3)+img*D3; out=light(room,q)
    out=out*(1-(sillm*.85*float(sm(8.9,9.8,t)*(1-sm(10.6,11.4,t))))[...,None])+(sillm*float(sm(8.9,9.8,t)*(1-sm(10.6,11.4,t))))[...,None]*np.array((168,178,196))*.85
    for n,(t0,x,y,life,s,p,near_) in enumerate(LEAF):
        u=(t-t0)/life
        if not 0<u<1: continue
        if near_: X=x+(170+40*math.sin(p))*u*life*.62+9*math.sin(p+u*7); Y=y+150*u*life*.62+7*math.sin(p*2+u*9); o=min(1,u*6,(1-u)*6)
        else: X=x+44*u**1.25*life+3*math.sin(p+u*8); Y=y+(hz+6+10*((p*7)%1)-y)*u**1.3+1.5*math.sin(p+u*10); o=min(1,u*8,(1-u)*5)
        dot(out,X,Y,s,LC[n%4],o,p+u*7,abs(math.sin(p+u*9)),True)
    if snow>.01:
        ww,hh=door_x1-door_x0,dy1-dy0
        for x,y,z,p in FL:
            v=1+int(z*2.99); s=.34+.95*z*z; Y=dy0+((y+(v+1)*t/DUR*2)%1)*hh; X=door_x0+((x+(v+1)*t/DUR*.9+.02*math.sin(TAU*2*t/DUR+p))%1)*ww; dot(out,X,Y,s,(232,236,244),snow*(.45+.40*z))
    return page(out)
if MODE=="still":
    f=[page(light(IM*(1-D3)+VW[k]*D3,SE[k])) for k in range(4)]; Image.fromarray(f[2]).save(OUT+".png"); c=[x[Y0:Y0+PH,X0:X0+PW] for x in f]; g=np.full((PH*2+14,PW*2+14,3),(250,247,240),np.uint8)
    for k in range(4): y,x=(k//2)*(PH+14),(k%2)*(PW+14); g[y:y+PH,x:x+PW]=c[k]
    Image.fromarray(g).save("Penorga_Four_Seasons_Views.png")

if MODE=="p":
    import time; a0=time.time(); check(frame,[0,4,8.5]); print("sec",round(time.time()-a0,1)); c=lambda x:frame(x)[Y0:Y0+PH,X0:X0+PW]
    Tm=[0,2.7,3.2,4.4,5.5,6.6,7.8,8.4,8.9,9.8,11.0,11.4]; F_=[c(x) for x in Tm]; Image.fromarray(np.vstack([np.hstack([cv2.resize(F_[j],(620,414),interpolation=cv2.INTER_AREA) for j in range(i,i+3)]) for i in range(0,12,3)])).save("z.png")
    Image.fromarray(np.vstack([np.hstack([cv2.resize(F_[j][15:375,640:870],None,fx=1.7,fy=1.7,interpolation=cv2.INTER_CUBIC) for j in g]) for g in ((1,2,4,6),(7,8,9,10))])).save("e.png")
if MODE=="r": run(frame,"seasons.wav",OUT+".mp4",crf=6)

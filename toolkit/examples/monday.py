import sys; sys.path[:0]=["../toolkit"]
from base import *
raw=np.asarray(Image.open("monday_raw.png").convert("RGB"),np.float32); page=np.asarray(Image.open("Penorga_Okay_By_Monday.png").convert("RGB")).copy(); PG=np.array((250,247,240),np.float32)
pap=np.median(np.concatenate([raw[:60].reshape(-1,3),raw[-60:].reshape(-1,3)]),0); RQ=np.clip(raw/pap,0,1.05)*PG
K=1110/1536.; OX,OY=-15.,824-370.; X0,X1,Y0,Y1=64,1024,560,1064          # the painted area on the page
A=page[Y0:Y1,X0:X1].astype(np.float32); hh,ww=A.shape[:2]; yy,xx=np.mgrid[0:hh,0:ww].astype(np.float32); XR=(xx+X0-OX)/K; YR=(yy+Y0-OY)/K
rng=np.random.default_rng(12); C=(888.,562.)
# ---- the light inside: how warm the paint is, and the same paint gone grey
lum=A@np.array((.3,.59,.11),np.float32); near=np.exp(-(((XR-885)/215)**2+((YR-560)/118)**2)**1.6); warm=np.clip((A[...,0]-A[...,2]-4)/22,0,1)*near; warm=cv2.GaussianBlur(warm.astype(np.float32),(0,0),1.2)[...,None]
loc=cv2.GaussianBlur(lum,(0,0),16); gl=np.clip(88+(lum-loc)*1.15+(lum-150)*.10,40,170)[...,None]*np.array((.97,1.0,1.045),np.float32); GREY=A*(1-warm)+gl*warm
paint=np.clip((236-A.min(2))/40,0,1); paint=cv2.GaussianBlur(paint,(0,0),.8)
st=cv2.GaussianBlur(rng.normal(0,1,(hh,ww)).astype(np.float32),(0,0),13); st/=st.std(); dist=np.hypot((XR-C[0])/1.75,(YR-C[1]))+st*13
def light(F,g,dst,ink):          # warm light lying on the paint around the opening
    if g<=0: return F
    w=(np.exp(-(dst/(62+52*g))**2)*ink*g)[...,None]; L=(F@np.array((.3,.59,.11),np.float32))[...,None]; tgt=np.clip(L*1.12+22,0,250)*np.array((1.20,1.00,.70),np.float32); return F*(1-.62*w)+np.minimum(tgt,252)*.62*w
# ---- brushstrokes lifted out of the painting: outline, where it lies when closed, how far it goes
ST=[([(378,432),(450,385),(540,376),(582,400),(572,452),(528,502),(455,480),(386,452)],(790,545),(-150,-36),-9,2.35),
 ([(768,430),(860,362),(922,368),(916,430),(872,482),(800,522),(764,500)],(905,505),(22,-108),7,2.0),
 ([(465,522),(530,512),(602,542),(622,582),(560,600),(498,582)],(835,612),(-118,60),-8,2.75),
 ([(545,384),(620,350),(712,390),(702,424),(650,446),(588,420)],(985,560),(150,-26),10,2.55),
 ([(1028,694),(1080,632),(1160,618),(1172,650),(1104,730),(1040,742)],(958,628),(104,74),8,3.0),
 ([(650,462),(700,420),(776,405),(766,470),(720,522),(668,526)],(872,572),(-64,-92),-12,3.25),
 ([(918,372),(1000,374),(1064,400),(992,434),(925,412)],(925,592),(76,-104),9,3.55),
 ([(362,524),(378,490),(400,456),(500,488),(532,508),(420,538)],(880,640),(-20,86),6,3.1)]
SP=[]
for p,at,go,ro,t0 in ST:
    p=np.array(p,np.float32); c=p.mean(0); q=c+(p-c)*1.10; x0,y0=(q.min(0)-26).astype(int); x1,y1=(q.max(0)+26).astype(int); m=np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillPoly(m,[np.round((q-(x0,y0))*16).astype(np.int32)],255,cv2.LINE_AA,4)
    sd=cv2.distanceTransform((m>127).astype(np.uint8),cv2.DIST_L2,5)-cv2.distanceTransform((m<=127).astype(np.uint8),cv2.DIST_L2,5)
    n=rng.normal(0,1,m.shape).astype(np.float32); ker=np.zeros((25,25),np.float32); cv2.line(ker,(2,19),(22,5),1.,1); n=cv2.filter2D(n,-1,ker/ker.sum()); n/=n.std(); big=cv2.GaussianBlur(rng.normal(0,1,m.shape).astype(np.float32),(0,0),9); big/=big.std()
    a=np.clip((sd+n*3.6+big*4.5)/1.6+.5,0,1); a=cv2.GaussianBlur(a,(0,0),.7); SP.append((np.dstack([RQ[y0:y1,x0:x1],a*255]).astype(np.float32),c-(x0,y0),np.array(at,np.float32),np.array(go,np.float32),ro,t0))
def key(t,ks):
    for (a,va),(b,vb) in zip(ks,ks[1:]):
        if a<=t<=b: return va+(vb-va)*float(sm(a,b,t))
    return ks[-1][1]
def opened(t,t0,i): return float(sm(t0,t0+3.1,t))*(1-float(sm(8.35+.13*(7-i),11.0+.12*(7-i),t)))
def frame(t):
    t=t%DUR; ph=TAU*t/DUR; g=float(sm(3.0,6.7,t))*(1-float(sm(8.5,10.9,t))); g*=1+.05*math.sin(4*ph)
    # the heavy paint around the gap is pressed outward a little and comes back; the outer edge never moves
    o=opened(t,2.2,0); r=np.hypot((XR-C[0])/1.5,YR-C[1])+1; push=(13*o+2.2*math.sin(3*ph))*np.exp(-((r-95)/85)**2); mx=(xx-(XR-C[0])/1.5/r*push).astype(np.float32); my=(yy-(YR-C[1])/r*push).astype(np.float32)
    k=np.clip(g*1.5,0,1); F=cv2.remap(GREY*(1-k)+A*k,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); wk=cv2.remap(warm[...,0] if warm.ndim==3 else warm,mx,my,cv2.INTER_LINEAR); F=light(F,g,dist,paint*(1-.72*wk))
    for i,(sp,c,at,go,ro,t0) in enumerate(SP):
        e=opened(t,t0,i); br=np.array((math.sin(3*ph+i*1.3),math.cos(3*ph+i*2.1)),np.float32)*2.0; pos=at+go*e+br; an=math.radians(ro*e+1.2*math.sin(3*ph+i)); cs,sn=math.cos(an)*K,math.sin(an)*K
        px,py=pos[0]*K+OX-X0,pos[1]*K+OY-Y0; M=np.array([[cs,-sn,px-cs*c[0]+sn*c[1]],[sn,cs,py-sn*c[0]-cs*c[1]]],np.float32); q=cv2.warpAffine(sp,M,(ww,hh),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0)); a=q[...,3]/255
        sh=cv2.GaussianBlur(np.roll(a,(3,2),(0,1)),(0,0),2.6)*(1-a)*paint; F*=(1-.30*sh)[...,None]; col=light(q[...,:3],g*.8,dist,np.ones_like(a)); F=F*(1-a[...,None])+col*a[...,None]
    O=page.copy(); O[Y0:Y1,X0:X1]=np.clip(F,0,255).astype(np.uint8); return O
if __name__=="__main__":
    if sys.argv[1]=="p":
        check(frame,[0,4.6,7.4]); T=[0,2.8,3.6,4.4,5.2,6.2,7.6,9.4,10.4]
        Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(x)[545:1075],(660,324),interpolation=cv2.INTER_AREA) for x in T[i:i+3]]) for i in range(0,9,3)])).save("z.png")
        Image.fromarray(np.vstack([np.hstack([frame(x)[640:1010,330:930] for x in z]) for z in ((0,4.4),(7.6,9.8))])).save("e.png")
    else: run(frame,"monday.wav","Penorga_Okay_By_Monday.mp4")

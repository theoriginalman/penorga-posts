# the whale's breath: puffs of 3D mist (volcano_smoke.py) thrown up from the blowhole, slowed by the air, carried right by one light draught and eaten away from the edges
from reverie import *
from volcano_smoke import volume,render
NX,NY=360,190; X0,Y0=BX0,BY0; TB=2.15; rg=np.random.default_rng(5); V=volume(96,5)
IB=int(np.argmin(np.abs(sx-200)))
def hole(t): X,Z,h,U,V_,s=body(t); x,y=proj(X[IB,12],Z[IB,12],h[IB,12]); return x,y
PF=[]
for i in range(30):
    q=i/29; t0=TB+.42*q**1.1; PF.append((t0,*hole(t0),(1-.60*q)*395*(.86+.28*rg.random()),math.radians(4+rg.normal(0,7)),rg.random()*9,.75+.5*rg.random(),1.7+.9*rg.random()))
def puffs(t):
    P=[]
    for t0,x,y,v,an,sd,sz,lf in PF:
        a=t-t0
        if not 0<a<lf*1.5: continue
        d=(1-math.exp(-2.9*a))/2.9*v; r=(4.0+21*(1-math.exp(-1.6*a))+2*a)*sz; er=-.55+1.95*sm(.15,1.42,a/lf)
        P.append((x+math.sin(an)*d*(1+.35*a)+17*a**1.35-X0,y-4-math.cos(an)*d-7*a-Y0,(sd-4.5)*2.2*min(a,1.5),r,sd,5*a,er,13+4*sz,1.,.50,1.))
    return np.array(P,f32) if P else None
def one(f):
    P=puffs(f/30); 
    if P is None: return np.zeros((NY,NX,4),np.float16)
    return cv2.GaussianBlur(render(V,P,NX,NY,2.,0.,0.,0.),(0,0),.8+.75*max(0,f/30-2.6)).astype(np.float16)
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    one(80)
    with ProcessPoolExecutor(2) as ex: out=np.stack(list(ex.map(one,range(360),chunksize=8)))
    out[:,:,:,:]*=sm(8,30,np.arange(NY))[None,:,None,None].astype(np.float16)
    print("max",out[...,3].max(),"end",[round(float(out[i,...,3].max()),3) for i in range(60,360,15)]); np.save("blow.npy",out)

import sys; sys.path[:0]=["../toolkit"]
from base import *
# whale and tail taken off the paper with clean edges, premultiplied-ready RGBA; body gets its centre line and half height
raw=np.asarray(Image.open("whale_raw.png").convert("RGB"),np.float32)
def clean(spr):
    c,a=spr[...,:3],spr[...,3]/255; m=(a>.5).astype(np.uint8); inn=cv2.erode(m,np.ones((7,7),np.uint8)); fill=cv2.inpaint(c.astype(np.uint8),((cv2.dilate(m,np.ones((9,9),np.uint8))>0)&(inn==0)).astype(np.uint8),4,cv2.INPAINT_TELEA).astype(np.float32)
    rim=np.clip(1-cv2.GaussianBlur(cv2.erode(m,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.),0,1)[...,None]; dark=(c.mean(2,keepdims=True)>150)*1.; k=np.clip(rim*1.6,0,1)*np.maximum(dark,.4)
    out=np.where((a>.02)[...,None],c*(1-k)+fill*k,fill); return np.dstack([out,a*255]).astype(np.float32)
B=clean(cutout(raw,(4,1070,300,760))); T=clean(cutout(raw,(950,1510,185,860)))
al=B[...,3]>128; xs=np.arange(B.shape[1]); top=np.full(len(xs),np.nan); bot=top.copy()
for x in xs:
    y=np.where(al[:,x])[0]
    if len(y): top[x],bot[x]=y[0],y[-1]
top0=top.copy(); f=lambda A,a,b:np.interp(xs,np.r_[xs[:a],xs[b:]],np.r_[A[:a],A[b:]])
ok=np.where(~np.isnan(top))[0]; top=np.interp(xs,ok,top[ok]); bot=np.interp(xs,ok,bot[ok])
top=f(top,585,725)                      # leave out the dorsal fin
bot=f(bot,310,520); bot=np.where((bot>228)&(xs>300)&(xs<560),226,bot)
e=905; top[e:]=top[e-8]; bot[e:]=bot[e-8]
g=lambda A:cv2.GaussianBlur(A.astype(np.float32)[None],(0,0),6)[0]
np.savez("whale_parts.npz",B=B,T=T,top=g(top),bot=g(bot),x0=ok[0],xe=e); print(ok[0],B.shape,T.shape,[(x,round(top[x]),round(bot[x])) for x in range(20,1060,80)])
G=np.array((222,130,60.)); s=lambda q:np.clip(q[...,:3]*q[...,3:]/255+G*(1-q[...,3:]/255),0,255).astype(np.uint8)
v=s(B).copy()
for x in xs: v[int(g(top)[x]),x]=(255,0,0); v[int(g(bot)[x]),x]=(0,255,0)
o=np.zeros((680,B.shape[1]+T.shape[1],3),np.uint8); o[:v.shape[0],:v.shape[1]]=v; q=s(T); o[:q.shape[0],B.shape[1]:]=q; Image.fromarray(o).save("parts.png")

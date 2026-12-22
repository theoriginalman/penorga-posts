import sys
exec(open("wc_bed_still.py").read().split('if __name__')[0])
K=1.0547
base=np.clip(STILL,0,255).astype(np.float32)
# painted areas only, so the bare paper never changes colour
paper=np.median(BASE[560:620,40:300].reshape(-1,3),axis=0)
ink=np.clip((np.abs(cv2.GaussianBlur(BASE,(0,0),6)-paper).max(axis=2)-14)/60,0,1)
def shade(pts):
    m=np.zeros((H*4,W*4),np.uint8); cv2.fillPoly(m,[np.round(np.array(pts)*K*4).astype(np.int32)],255,cv2.LINE_AA)
    return cv2.GaussianBlur(cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255,(0,0),1.0)
def lit(cx,pts):
    cy=930*K; dx=X-cx; dy=Y-cy
    halo=np.exp(-(dx**2+dy**2)/(2*105.0**2))
    wide=np.exp(-(dx**2+(dy*0.9)**2)/(2*215.0**2))
    # light spilling up and down out of the shade
    ang=np.abs(dx)/(np.abs(dy)*0.62+30); cone=np.exp(-ang**2*0.9)*np.exp(-np.abs(dy)/125.0)
    g=np.clip(0.30*halo+0.26*wide+0.42*cone,0,0.8)*ink
    im=base*(1+g[...,None]*np.array((1.05,0.66,0.12),np.float32))
    im=im+(np.array((255,212,140),np.float32)-im)*(g[...,None]*0.42)
    s=shade(pts)[...,None]
    yy=np.clip((Y/K-900)/60,0,1)[...,None]
    glow=np.array((255,226,160),np.float32)*(1-yy)+np.array((255,241,200),np.float32)*yy
    tex=(base/np.maximum(cv2.GaussianBlur(base,(0,0),5),1))
    im=im*(1-s)+np.clip(glow*tex,0,255)*s
    return np.clip(im,0,255).astype(np.uint8)
b8=base.astype(np.uint8)
LL=lit(165*K,[(143,900),(188,900),(203,961),(127,961)])
LR=lit(858*K,[(834,900),(882,900),(896,961),(819,961)])
# curtains
x0,x1,y0,y1=380,710,628,947
gx,gy=np.meshgrid(np.arange(x0,x1,dtype=np.float32),np.arange(y0,y1,dtype=np.float32))
v=np.clip((gy-645)/300,0,1)**1.3
wl=sm(398,424,gx)*(1-sm(494,526,gx))*v; wr=sm(553,585,gx)*(1-sm(664,690,gx))*v
def on(t,a,b):   # soft bulb warm-up and fade, period 6 s
    u=t%6.0
    return float(sm(a,a+0.22,u)*(1-sm(b,b+0.35,u)))
def frame(t):
    t=t%DUR; p=TAU*t/DUR
    l=on(t,0.25,2.75); r=on(t,3.25,5.55)
    f=b8
    if l>0: f=cv2.addWeighted(LL,l,b8,1-l,0)
    elif r>0: f=cv2.addWeighted(LR,r,b8,1-r,0)
    f=f.copy()
    d=wl*(8.5*np.sin(2*p-gy/95)+2.5*np.sin(5*p-gy/50+gx/30))+wr*(8.5*np.sin(2*p-gy/95+0.9)+2.5*np.sin(5*p-gy/50-gx/30))
    src=f[y0:y1].copy()
    f[y0:y1,x0:x1]=cv2.remap(src,(gx-d).astype(np.float32),(gy-y0).astype(np.float32),cv2.INTER_CUBIC)
    return f
if __name__=="__main__":
    m=sys.argv[1]
    if m=="loopcheck": print(float(np.abs(frame(0).astype(np.float32)-frame(DUR)).mean()),"max both lit",max(min(on(i/30,0.25,2.75),on(i/30,3.25,5.55)) for i in range(360)),file=sys.stderr)
    elif m=="preview":
        a=np.hstack([frame(1.5),frame(4.4)]); Image.fromarray(a).save("/home/claude/wc/bed_prev.png")
        print("paper change",np.abs(LL[:560].astype(int)-b8[:560]).max(),np.abs(LL[1330:].astype(int)-b8[1330:]).max(),np.abs(LL[600:1300,:20].astype(int)-b8[600:1300,:20]).max())
    elif m=="render":
        for i in range(int(DUR*FPS)): sys.stdout.buffer.write(frame(i/FPS).tobytes())

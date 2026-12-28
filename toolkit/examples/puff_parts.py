import sys; sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
# parts for "I had the whole argument ready": the two fish taken off their flat ground, fins apart from bodies
R_=np.asarray(Image.open("fish_raw.png").convert("RGB"),np.float32); h,w=R_.shape[:2]; f32=np.float32
C0=np.median(np.concatenate([R_[:60].reshape(-1,3),R_[-60:].reshape(-1,3)]),0)
d=np.abs(cv2.GaussianBlur(R_,(0,0),.8)-C0).max(2); m=(d>24).astype(np.uint8); n,l,s,c=cv2.connectedComponentsWithStats(m)
k1=lambda P:[(440+x/3,260+y/3) for x,y in P]; k2=lambda P:[(20+x/2.2,140+y/2.2) for x,y in P]; k3=lambda P:[(900+x/2.2,360+y/2.2) for x,y in P]
def poly(P,g=0):
    z=np.zeros((h*2,w*2),np.uint8); cv2.fillPoly(z,[np.round(np.array(P)*2).astype(np.int32)],255); z=cv2.resize(z,(w,h),interpolation=cv2.INTER_AREA).astype(f32)/255
    return z
FIN={"At":k2([(290,480),(262,530),(250,575),(252,615),(270,660),(302,694),(260,900),(-20,900),(-20,300),(290,300)]),
 "Ad":k2([(692,140),(650,168),(600,205),(565,250),(548,303),(500,320),(400,320),(400,0),(700,0)]),
 "Aa":k2([(418,900),(440,938),(468,995),(500,1045),(534,1092),(534,1185),(320,1185),(320,890)]),
 "Bt":k3([(1124,185),(1150,205),(1163,250),(1155,290),(1118,325),(1118,480),(1363,480),(1363,60),(1124,60)]),
 "Bd":k3([(822,120),(870,132),(915,155),(944,174),(955,176),(1040,150),(1040,20),(822,20)]),
 "Ba":k3([(850,389),(890,376),(930,358),(966,345),(975,343),(1040,375),(1040,480),(850,480)])}
PEC={"Ap":k1([(497,362),(440,318),(400,288),(345,250),(300,230),(215,203),(165,197),(120,228),(112,262),(92,290),(94,335),(76,375),(82,420),(76,465),(92,520),(90,545),(112,580),(118,620),(140,650),(160,690),(195,722),(212,745),(250,757),(310,738),(360,690),(395,650),(440,612),(480,588),(505,560),(512,500),(505,420)]),
 "Bp":k3([(468,240),(520,236),(570,224),(620,217),(645,226),(656,250),(661,285),(655,325),(640,350),(625,380),(600,400),(575,412),(550,411),(515,382),(480,350),(462,335),(450,300),(452,262)])}
def unmix(rgb,al):      # take the teal ground out of the colour
    a=al[...,None]; return np.clip((rgb-(1-a)*C0)/np.maximum(a,.25),0,255)
out={}
for F_ in "AB":
    x_=(R_[...,0]*0+1); lab=l==(1+np.argmax(s[1:,4]) if F_=="A" else 1+np.argsort(s[1:,4])[-2]); mk=lab.astype(np.uint8)
    # fill holes
    inv=(1-mk).astype(np.uint8); _,li=cv2.connectedComponents(inv); mk=(li!=li[0,0]).astype(f32); soft=np.clip((cv2.GaussianBlur(mk,(0,0),1.0)-.42)/.5,0,1)
    fins=np.zeros((h,w),f32)
    for k in [k for k in FIN if k[0]==F_]:
        p=poly(FIN[k]); fins=np.maximum(fins,p); grow=cv2.dilate(p,np.ones((9,9),np.uint8)); see=np.clip((np.abs(R_-C0).max(2)-6)/62,0,1); see=cv2.GaussianBlur(see,(0,0),.7)
        a=soft*grow*(.42+.58*see); out[k]=np.dstack([unmix(R_,np.clip(a,.45,1)),a]).astype(f32)
    k=F_+"p"; p=cv2.GaussianBlur(poly(PEC[k]),(0,0),.8); out[k]=np.dstack([R_,p]).astype(f32)
    body=soft*(1-fins); mb=(body>.5).astype(np.uint8)
    # clean rim colours, and skin painted in behind the pectoral fin
    er=cv2.erode(mb,np.ones((7,7),np.uint8)); hole=cv2.dilate((p>.02).astype(np.uint8),np.ones((11,11),np.uint8)); piv=k1([(560,470)])[0] if F_=="A" else k3([(420,290)])[0]
    X,Y=np.meshgrid(np.arange(w),np.arange(h)); keep=((X>piv[0]-24) if F_=="A" else (X<piv[0]+22)); hole=(hole>0)&~keep | ((p>.02)&False)
    good=((er>0)&~hole).astype(f32); S=R_*good[...,None]; base=None
    for sg in (60,30,14,7,3.5):
        nn=cv2.GaussianBlur(S,(0,0),sg); dd=cv2.GaussianBlur(good,(0,0),sg)[...,None]; v=nn/np.maximum(dd,1e-4); q=np.clip(dd*5-.3,0,1); base=v if base is None else base*(1-q)+v*q
    if F_=="A": src=R_[470:680,330:640]
    else: src=R_[505:545,1040:1240]
    rat=np.clip(src/np.maximum(cv2.GaussianBlur(src,(0,0),6),3),.7,1.4); rat=np.concatenate([rat,rat[:,::-1]],1); rat=np.concatenate([rat,rat[::-1]],0); T=np.tile(rat,(h//rat.shape[0]+1,w//rat.shape[1]+1,1))[:h,:w]
    fill=np.clip(base*(1+(T-1)*.9),0,255)
    if F_=="A": q_=np.roll(R_,(8,152),(0,1)); fill=np.clip(base+(q_-cv2.GaussianBlur(q_,(0,0),26))*.95,0,255)      # real skin borrowed from further back
    hs=cv2.GaussianBlur(hole.astype(f32),(0,0),4)[...,None]; hs=np.clip(hs*1.6-.1,0,1)
    B=R_*(1-hs)+fill*hs; rim=(1-cv2.GaussianBlur(cv2.erode(mb,np.ones((5,5),np.uint8)).astype(f32),(0,0),1.2))[...,None]; B=B*(1-rim)+np.clip(base,0,255)*rim
    out[F_+"b"]=np.dstack([B,body]).astype(f32); print(F_,body.sum())
np.savez("parts.npz",**out)
g=np.array((70,70,80.)); sh=lambda q:np.clip(q[...,:3]*q[...,3:]+g*(1-q[...,3:]),0,255).astype(np.uint8)
v=sh(out["Ab"]); v2=sh(out["Bb"]); v=np.where((out["Bb"][...,3:]>0),v2,v)
z=np.full((h,w,3),70,f32)
for k in out:
    if k[1]!="b": a=out[k][...,3:]; z=z*(1-a)+out[k][...,:3]*a
Image.fromarray(np.vstack([v,np.clip(z,0,255).astype(np.uint8)])).save("parts.png")

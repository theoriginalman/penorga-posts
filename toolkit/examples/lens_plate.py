import numpy as np, cv2
r=cv2.imread("lens_raw.png").astype(np.float32); H,W=r.shape[:2]
m=np.zeros((H,W),np.uint8)
cv2.fillPoly(m,[np.array([[668,176],[700,176],[960,372],[1010,372],[1010,430],[900,430],[628,258],[640,238]])],255)      # beam outside the lens
cv2.fillPoly(m,[np.array([[900,60],[1000,60],[1000,360],[880,360]])],255)   # smoke
cv2.circle(m,(937,397),105,255,-1); m[330:662,885:1095]=255
# keep pot
pot=np.zeros_like(m); cv2.ellipse(pot,(1007,656),(91,13),0,0,360,255,-1); pot[656:830,900:1110]=255
# rim of the lens stays
rim=np.zeros_like(m); cv2.ellipse(rim,(594,163),(126,83),-56,0,360,255,-1); 
m[(pot>0)|(rim>0)]=0
hole=cv2.dilate(m,np.ones((9,9)))>0; hole[(pot>0)|(rim>0)]=False
# low frequencies: membrane fill; detail: from clean wall to the right
known=(~hole)&(rim==0)&(pot==0); known[640:]=False
low=np.zeros_like(r); k=known.astype(np.float32)
acc=np.zeros_like(r); wt=np.zeros((H,W),np.float32)+1e-9
for s,g in ((8,1),(25,1e-2),(70,1e-4),(160,1e-6)):
    b=cv2.GaussianBlur(k,(0,0),s); a=cv2.GaussianBlur(r*k[...,None],(0,0),s); acc+=a*g; wt+=b*g
low=cv2.GaussianBlur(acc/wt[...,None],(0,0),6)
src=r[60:640,1115:1520]; det=src-cv2.GaussianBlur(src,(0,0),14)
tile=np.vstack([np.hstack([det,det[:,::-1]])]*2+[]); tile=np.hstack([tile,tile]); tile=tile[:H,:W]
if tile.shape[1]<W: tile=np.hstack([tile,tile])[:,:W]
tile=np.pad(tile,((0,max(0,H-tile.shape[0])),(0,0),(0,0)),mode="reflect")
fill=np.clip(low+tile*np.clip(low.mean(2,keepdims=True)/18,.6,1.4),0,255)
a=cv2.GaussianBlur(hole.astype(np.float32),(0,0),5); a=np.where((pot>0)|(rim>0),0,a)[...,None]
a=np.clip(a*1.6,0,1); o=r*(1-a)+fill*a
# stem foot over the soil and rim: copy soil from the side
o0=o.copy(); 
sm=np.zeros((H,W),np.float32); cv2.fillPoly(sm,[np.array([[1000,640],[1015,640],[1016,658],[999,658]])],1.); sm=cv2.GaussianBlur(sm,(0,0),2)[...,None]
o=o*(1-sm)+np.roll(o0,24,1)*sm
cv2.imwrite("lens_clean.png",np.clip(o,0,255).astype(np.uint8))
z=np.hstack([cv2.resize(r[40:300,470:760],None,fx=3,fy=3),cv2.resize(o[40:300,470:760],None,fx=3,fy=3)]); cv2.imwrite("z.png",z)
cv2.imwrite("e.png",np.clip(o*1.8,0,255))

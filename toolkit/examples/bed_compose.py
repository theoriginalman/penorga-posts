import numpy as np, cv2
from PIL import Image
W,H=1080,1350; S=1.0
raw=np.asarray(Image.open("/home/claude/wc/bed_raw.png").convert("RGB").resize((W,H),Image.LANCZOS),np.float32)
top=raw[:300][::-1]
canvas=np.zeros((H,W,3),np.float32)
for y0 in range(0,H,300):
    blk=top if (y0//300)%2==0 else raw[:300]
    h=min(300,H-y0); canvas[y0:y0+h]=blk[:h]
canvas=cv2.GaussianBlur(canvas,(0,0),0.6)
sw,sh=int(W*S),int(H*S); ox=(W-sw)//2; oy=H-sh
sc=cv2.resize(raw,(sw,sh),interpolation=cv2.INTER_AREA)
Yy,Xx=np.mgrid[0:sh,0:sw].astype(np.float32)
def sm(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
FM=sm(0,70,Xx)*sm(0,70,sw-1-Xx)*sm(0,90,Yy)
canvas[oy:oy+sh,ox:ox+sw]=canvas[oy:oy+sh,ox:ox+sw]*(1-FM[...,None])+sc*FM[...,None]
Image.fromarray(np.clip(canvas,0,255).astype(np.uint8)).save("/home/claude/wc/bed_canvas.png")

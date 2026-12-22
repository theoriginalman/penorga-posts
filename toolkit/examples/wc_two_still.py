import numpy as np, math, sys, cv2
from PIL import Image, ImageDraw, ImageFont
W,H=1080,1350
BASE=np.asarray(Image.open("/home/claude/wc/dis_canvas.png").convert("RGB").resize((W,H),Image.LANCZOS),np.float32)
CR="/usr/share/fonts/truetype/google-fonts/ofl/crimsontext/"
fq=ImageFont.truetype(CR+"CrimsonText-SemiBold.ttf",60); fa=ImageFont.truetype(CR+"CrimsonText-Bold.ttf",36)
TXT=np.array((40,40,44),np.float32); BRN=np.array((140,86,48),np.float32)
t_=Image.new("L",(W,H),0); d=ImageDraw.Draw(t_); t2=Image.new("L",(W,H),0); d2=ImageDraw.Draw(t2)
def centre(dr,txt,font,y):
    bb=dr.textbbox((0,0),txt,font=font,features=['-liga']); dr.text(((W-(bb[2]-bb[0]))/2-bb[0],y),txt,font=font,fill=255,features=['-liga'])
Y0=320
for i,l in enumerate(["The only way to have a friend","is to be one."]): centre(d,l,fq,Y0+i*76)
centre(d2,"Ralph Waldo Emerson",fa,Y0+2*76+30)
ta=np.asarray(t_,np.float32)/255; ta2=np.asarray(t2,np.float32)/255
la=np.asarray(Image.open("/home/claude/skillpkg/penorga-video-posters/assets/penorga_logo.png"),np.float32)[...,3]/255
lg=np.zeros((H,W),np.float32); lg[66:66+la.shape[0],778:778+la.shape[1]]=la
Y,X=np.mgrid[0:H,0:W].astype(np.float32)
FPS,DUR=30,12.0; TAU=2*math.pi
def sm(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
STILL=BASE.copy()
STILL=STILL*(1-ta[...,None]*0.95)+TXT*ta[...,None]*0.95
STILL=STILL*(1-ta2[...,None])+BRN*ta2[...,None]
STILL=STILL*(1-lg[...,None])+np.array((42,40,40))*lg[...,None]
if __name__=="__main__":
    Image.fromarray(np.clip(STILL,0,255).astype(np.uint8)).save("Penorga_Friend2_WC_4x5.png")

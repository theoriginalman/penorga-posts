"""Book page style poster: still(painting, crop, lines, author, out). See the project's book-page-style notes."""
import os, numpy as np
from PIL import Image, ImageDraw, ImageFont
T=os.path.join(os.path.dirname(os.path.abspath(__file__)),"../toolkit") if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)),"fonts")) else os.path.dirname(os.path.abspath(__file__))
INK=(30,29,28)
def font(s):
    for p in (f"{T}/fonts/CrimsonText-Regular.ttf","/usr/share/fonts/truetype/google-fonts/ofl/crimsontext/CrimsonText-Regular.ttf"):
        if os.path.exists(p): return ImageFont.truetype(p,s)
    raise FileNotFoundError("CrimsonText-Regular.ttf")
def still(painting,crop,lines,author,out,gamma=1.,y=None):
    im=Image.new("RGB",(1080,1350),(250,247,240)); d=ImageDraw.Draw(im); y=y or (250 if author else 278)
    for l in lines:
        assert d.textlength(l,font=font(54),features=["-liga"])<952,l
        d.text((540,y),l,font=font(54),fill=INK,anchor="ms",features=["-liga"]); y+=68
    if author: d.text((540,y-68+74),author,font=font(36),fill=INK,anchor="ms",features=["-liga"])
    p=Image.open(painting).convert("RGB").crop(crop).resize((952,635),Image.LANCZOS)
    im.paste(p.point([int(255*(i/255)**gamma+.5) for i in range(256)]*3),(64,548))
    a=Image.open(f"{T}/logo.png").getchannel("A").point([max(0,min(255,int((i-45)*255/190))) for i in range(256)]); a=a.crop(a.getbbox()); x=(1080-a.width)//2
    im.paste(Image.new("RGB",a.size,INK),(x,1240),a)
    d.rectangle((x-40-130,1261,x-41,1262),fill=INK); d.rectangle((x+a.width+40,1261,x+a.width+169,1262),fill=INK)
    im.save(out)
def free(painting,lines,author,out,width=1100,cy=838,y=None):
    """No frame: paint on bare paper goes straight onto the page. The painting's own paper is divided out."""
    im=Image.new("RGB",(1080,1350),(250,247,240)); im.save(out); still(painting,(0,0,1536,1024),lines,author,out,1.,y); pg=np.asarray(Image.open(out).convert("RGB"),np.float32).copy(); pg[540:1190]=(250,247,240)
    r=np.asarray(Image.open(painting).convert("RGB"),np.float32); pap=np.median(np.concatenate([r[:60].reshape(-1,3),r[-60:].reshape(-1,3)]),0); q=np.clip(r/pap,0,1.08); d=np.clip((1-q.min(2)-.035)/.05,0,1)[...,None]; q=1-(1-q)*d
    h=round(width*r.shape[0]/r.shape[1]); q=np.stack([np.asarray(Image.fromarray(q[...,i]).resize((width,h),Image.LANCZOS)) for i in range(3)],2); x0,y0=540-width//2,cy-h//2
    a=max(0,x0),max(0,y0); b=min(1080,x0+width),min(1350,y0+h); pg[a[1]:b[1],a[0]:b[0]]*=q[a[1]-y0:b[1]-y0,a[0]-x0:b[0]-x0]
    Image.fromarray(np.clip(pg,0,255).astype(np.uint8)).save(out)
if __name__=="__main__":
    still("desk_raw.png",(236,157,1536,1024),["If I loved you less, I might be able","to talk about it more."],"Jane Austen","Penorga_If_I_Loved_You_Less.png",.92)

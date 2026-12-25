import sys; sys.path.insert(0,"../toolkit")
from base import *
raw=np.asarray(Image.open("owl_raw.png").convert("RGB"),np.float32); h,w=raw.shape[:2]
# local paper colour (the page has soft warm patches), so the cut is clean everywhere
g=cv2.GaussianBlur(raw,(0,0),1.2); grad=np.abs(raw-cv2.GaussianBlur(raw,(0,0),6)).max(2); m=(cv2.GaussianBlur(grad,(0,0),6)<4).astype(np.float32); m=cv2.erode(m,np.ones((9,9)))
hole=np.zeros((h,w),np.float32); hole[30:990,30:625]=1; m*=1-hole
bg=cv2.GaussianBlur(raw*m[...,None],(0,0),25)/np.maximum(cv2.GaussianBlur(m,(0,0),25),1e-4)[...,None]
far=cv2.GaussianBlur(raw*m[...,None],(0,0),160)/np.maximum(cv2.GaussianBlur(m,(0,0),160),1e-4)[...,None]
k=np.clip(cv2.GaussianBlur(m,(0,0),25)*8,0,1)[...,None]; bg=bg*k+far*(1-k)
def cut(box,th):
    x0,x1,y0,y1=box; r=raw[y0:y1,x0:x1]; b=bg[y0:y1,x0:x1]; d=np.abs(cv2.GaussianBlur(r,(0,0),.8)-b).max(2)
    _,l=cv2.connectedComponents((d<th).astype(np.uint8),connectivity=4); m=(l!=l[0,0]).astype(np.uint8)
    _,l,s,_=cv2.connectedComponentsWithStats(m); m=(l==1+np.argmax(s[1:,4])).astype(np.float32); a=np.clip((cv2.GaussianBlur(m,(0,0),.9)-.45)/.5,0,1)
    return np.dstack([r,a*255]).astype(np.float32)
OWL=cut((20,650,20,1005),38)
LV=[cut(b,40) for b in [(705,880,50,345),(880,1105,60,345),(1120,1285,70,340),(1305,1470,60,350),(675,925,350,615),(940,1110,375,620),(1130,1285,355,630),(1300,1515,370,625)]]
RAKE=cut((705,1520,670,940),30)
if __name__=="__main__":
    def on(s,c=(70,110,90)): a=s[...,3:]/255; return np.clip(s[...,:3]*a+np.array(c)*(1-a),0,255).astype(np.uint8)
    Image.fromarray(on(OWL)).save("a.png"); Image.fromarray(np.hstack([cv2.resize(on(s),(260,340)) for s in LV])).save("b.png"); Image.fromarray(on(RAKE)).save("c.png"); Image.fromarray(raw[60:220,220:460].astype(np.uint8)).resize((1440,960),Image.LANCZOS).save("d.png")

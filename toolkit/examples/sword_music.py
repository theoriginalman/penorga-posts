import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(88); t=s.t; T=s.tone; r=np.random.default_rng(6); env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); st=env(1.1,4.6,8.2,11.3); rn=env(2.3,4.9,7.9,10.2)
g=.6+.55*(.55*np.sin(TAU*3*t/DUR)+.30*np.sin(TAU*7*t/DUR+1.3))
# outside, heard from inside the hall
s.sig+=s.noise(160,700)*(.012+.075*st*np.clip(g,.1,2))+s.noise(700,1700)*.022*st*np.clip(g,.1,2)+rn*(s.noise(900,3600)*.060+s.noise(3600,8000)*.014)
for k in range(150):
    a=r.uniform(2.6,10.1); L=int(r.uniform(.012,.03)*s.SR); tt=np.arange(L)/s.SR; f=r.uniform(900,2300); np.add.at(s.sig,(int(a*s.SR)+np.arange(L))%s.N,.020*r.random()*float(np.interp(a,t,rn))*np.sin(TAU*f*tt)*np.exp(-tt/.006))
def thunder(a,p,L_=3.6):
    L=int(L_*s.SR); tt=np.arange(L)/s.SR; n=r.normal(size=L); n=np.cumsum(n-n.mean()); n-=np.convolve(np.pad(n,2000,"edge"),np.ones(4001)/4001,"valid"); n=np.convolve(n,np.ones(140)/140,"same"); n/=np.abs(n).max(); roll=sum(q*np.exp(-((tt-c)/w)**2) for q,c,w in ((1,.28,.20),(.7,.75,.28),(.5,1.35,.35),(.3,2.1,.5))); np.add.at(s.sig,(int(a*s.SR)+np.arange(L))%s.N,p*n*roll*np.minimum(1,(L_-tt)/.4))
thunder(6.05,.62); thunder(8.0,.34)
# the sword: one steady low note, and a thin ring when the light touches it
s.sig+=.080*T(73.42,((1,1),(2,.5),(3,.22),(4,.08)))+.050*T(110.0,((1,1),(2,.35),(3,.12)))
for a,p in ((5.70,1.),(7.46,.5)):
    L=int(3.2*s.SR); tt=np.arange(L)/s.SR; x=sum(q*np.sin(TAU*f*tt)*np.exp(-tt/d) for f,q,d in ((1174.7,1,1.0),(1762.5,.45,.7),(2794,.22,.4),(3951,.1,.22)))*np.minimum(1,tt/.02)*np.minimum(1,(3.2-tt)/.3); np.add.at(s.sig,(int(a*s.SR)+np.arange(L))%s.N,.040*p*x)
# a few plucked notes, like a guqin, never hurried
def pluck(f,a,v,d=1.6):
    L=int(3.4*s.SR); tt=np.arange(L)/s.SR; ff=f*(1+.004*np.exp(-tt/.05)+.0016*np.sin(TAU*4.6*tt)*sm(.25,.8,tt)); ph=TAU*np.cumsum(ff)/s.SR; x=sum(np.sin(k*ph)*(.9/k**1.25)*np.exp(-tt*k**.7/d) for k in range(1,9))*np.minimum(1,tt/.003)*np.minimum(1,(3.4-tt)/.4); np.add.at(s.sig,(int(a*s.SR)+np.arange(L))%s.N,v*x)
for f,a,v in [(146.83,.15,.17),(220.0,1.35,.13),(261.63,2.35,.12),(293.66,3.35,.14),(220.0,4.7,.13),(146.83,5.72,.17),(261.63,7.0,.12),(220.0,8.2,.13),(196.0,9.3,.13),(174.61,10.3,.12),(196.0,11.2,.10),(73.42,.15,.15),(73.42,5.72,.15)]: pluck(f,a,v)
s.save("sword.wav")

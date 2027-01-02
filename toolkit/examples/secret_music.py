import sys; sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
# three candles, three voices. When two go out, one is left playing alone.
s=Score(41); t=s.t; T=s.tone; e=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); off=lambda a,b,c,d:1-e(a,b,c,d)
L=off(5.3,6.3,9.9,11.2); R=off(6.45,7.45,10.3,11.6); M=1.; br=lambda k,p:1+.10*np.sin(TAU*k*t/DUR+p)
C=((1,1),(2,.5),(3,.26),(4,.1),(5,.05))
s.sig+=.060*M*T(73.42,C)*br(2,0)+.034*M*T(110.0,C)*br(3,1)+.036*L*T(174.61,C)*br(4,.5)+.032*R*T(220.0,C)*br(5,2.)
n=s.noise(120,900)
def puff(a,v,lo=250,hi=1500,dec=.16):
    x=s.noise(lo,hi); s.sig[:]+=v*x*np.where(t>a,np.exp(-np.maximum(t-a,0)/dec),np.exp(-np.maximum(a-t,0)/.05))
fl=.5+.3*np.sin(TAU*5*t/DUR)*np.sin(TAU*17*t/DUR+1); s.sig+=n*.012*fl                       # the small sound of a flame
puff(6.12,.10); puff(7.27,.085)
P=s.piano
# one tells, one answers
for f,a,v in [(146.83,.05,.20),(220.0,.05,.10),
              (293.66,1.25,.17),(329.63,1.6,.12),(349.23,1.95,.15),(440.0,2.55,.11),(523.25,2.8,.08),
              (293.66,3.35,.17),(329.63,3.7,.12),(311.13,4.05,.14),(440.0,4.6,.10),(466.16,4.85,.08),
              (116.54,5.45,.17),(349.23,6.05,.12),(110.0,6.65,.17),(277.18,7.15,.11),
              (146.83,8.0,.17),(164.81,8.7,.10),(174.61,9.1,.11),
              (349.23,10.05,.11),(440.0,10.5,.10),(110.0,10.5,.13),(277.18,11.25,.10)]: P(f,a,v,2.1)
s.save("secret.wav")

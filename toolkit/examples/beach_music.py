import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(47); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.3),(3,.07))
s.sig+=.11*T(73.42)
# walking along, one note a step
for f,a in zip((440.0,493.88,554.37,587.33,659.25),(.35,.82,1.29,1.76,2.20)): s.piano(f,a+.05,.17,1.2)
s.piano(698.46,2.66,.13,.8)
# down
s.piano(116.54,3.0,.26,1.8); s.piano(174.61,3.02,.13,1.5); s.piano(466.16,3.05,.09,1.2)
# hurrying off
for f,a in zip((440.0,466.16,440.0,392.0),(4.05,4.27,4.49,4.70)): s.piano(f,a+.04,.13,.6)
# the wave: the sea swells under a slow, kind melody
w=np.interp(t,[0,5.0,7.4,9.6,11.6,12],[0,0,1,.5,0,0]); w=np.convolve(np.pad(w,4000,"wrap"),np.ones(8001)/8001,"valid")
n=s.noise(180,2200); lo=s.noise(60,420); s.sig+=n*w*.17+lo*w*.16
s.sig+=env(5.6,7.4,10.0,11.6)*(.10*T(146.83,H)+.07*T(220.0,H)+.06*T(369.99,H))
for f,a,v in [(587.33,6.5,.18),(739.99,7.2,.20),(880.0,7.9,.19),(739.99,8.7,.17),(659.25,9.4,.17),(587.33,10.2,.18),(554.37,11.1,.12)]: s.piano(f,a,v,2.1)
s.piano(146.83,7.2,.14,2.4); s.piano(110.0,9.4,.12,2.2)
s.save("beach.wav")

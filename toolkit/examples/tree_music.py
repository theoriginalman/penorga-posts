import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(66); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.32),(3,.1))
W=.10+.90*sm(1.5,4.4,t)*(1-sm(6.9,9.4,t)); G=W*(1+.16*np.sin(TAU*5*t/12+1)+.10*np.sin(TAU*8*t/12))
s.sig+=s.noise(150,900)*.17*G**1.3+s.noise(900,3200)*.055*G**1.8          # the wind itself
# calm: a slow phrase in D minor
s.sig+=.12*T(73.42)+(1-env(3.0,4.6,8.4,10.2))*.05*T(174.61,H)
for f,a,v in [(293.66,.15,.18),(440.0,.95,.16),(415.30,1.8,.14),(440.0,2.6,.15)]: s.piano(f,a,v,2.1)
# the storm: the cello climbs under it, the piano holds one stubborn note
s.sig+=env(2.8,4.8,6.6,8.2)*(.12*T(77.78,H)+.09*T(116.54,H)+.06*T(233.08,H))
for i,a in enumerate((3.4,4.05,4.7,5.35,6.0,6.65)): s.piano(146.83,a,.13+.015*i,1.1); s.piano((466.16,440.0,523.25,466.16,587.33,554.37)[i],a+.32,.13+.01*i,1.6)
s.piano(73.42,4.7,.18,2.6); s.piano(55.0,6.0,.17,2.8)
# it lets go; the tree is still there
s.sig+=env(7.4,8.8,10.2,11.8)*(.10*T(146.83,H)+.07*T(220.0,H)+.05*T(349.23,H))
for f,a,v in [(587.33,7.5,.19),(523.25,8.3,.17),(440.0,9.1,.18),(349.23,10.0,.16),(329.63,10.9,.14)]: s.piano(f,a,v,2.4)
s.piano(73.42,9.1,.15,2.6)
s.save("tree.wav")

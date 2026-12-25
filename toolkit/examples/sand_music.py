import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(95); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.3),(3,.08))
# falling sand: a thin trickle, then the long slide, then the pour that builds him again
hs=s.noise(2200,7000); md=s.noise(500,1800)
s.sig+=hs*(.022*(1-sm(2.6,3.4,t)+sm(11.6,11.9,t)).clip(0,1)+.050*env(2.3,3.4,3.9,4.6)+.105*env(3.8,5.0,6.2,7.6)+.075*env(7.8,8.8,10.4,11.6))+md*(.10*env(4.0,5.2,6.3,7.7)+.05*env(8.0,9.0,10.3,11.4))
# one low note every second, like a clock with no face
for k in range(12): s.piano(110.0 if k%2 else 146.83,k+.02,.13,.7)
s.sig+=.10*T(73.42)+.05*T(110.0,H)
# he plays with it
for f,a,v in [(440.0,.5,.17),(523.25,1.0,.15),(493.88,1.75,.15)]: s.piano(f,a,v,1.9)
# it takes him
s.sig+=env(3.0,4.8,6.8,8.4)*(.09*T(87.31,H)+.07*T(130.81,H)+.05*T(207.65,H))
for f,a,v in [(440.0,2.75,.15),(415.30,3.5,.16),(392.0,4.25,.17),(349.23,5.0,.17),(329.63,5.75,.16),(293.66,6.5,.17),(220.0,7.4,.15)]: s.piano(f,a,v,2.1)
# and he is given another handful
s.sig+=env(8.2,9.6,10.8,11.9)*(.08*T(146.83,H)+.06*T(220.0,H)+.05*T(349.23,H))
for f,a,v in [(293.66,8.5,.13),(349.23,9.25,.14),(440.0,10.0,.15),(587.33,10.75,.16),(523.25,11.5,.12)]: s.piano(f,a,v,2.0)
s.save("sand.wav")

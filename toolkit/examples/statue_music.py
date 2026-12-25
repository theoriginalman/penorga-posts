import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(77); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.32),(3,.1))
# a quiet hall: low cello, two slow notes like people kneeling
s.sig+=.13*T(65.41)+.07*T(98.0,H)
for f,a,v in [(392.0,.1,.17),(311.13,.8,.15)]: s.piano(f,a,v,2.1)
# the crack runs down, stone grinds open
n=s.noise(70,520); hi=s.noise(1400,4200)
s.sig+=n*.13*env(1.5,2.0,2.8,3.3)+n*.24*env(2.9,3.9,4.8,5.9)
for a,v in ((1.55,.05),(1.95,.06),(2.4,.05),(3.1,.05),(3.7,.04)): u=t-a; s.sig+=hi*v*np.where(u>=0,np.minimum(1,u/.004)*np.exp(-np.clip(u,0,9)/.045),0)
for f,a,v in [(293.66,1.65,.12),(277.18,2.4,.12)]: s.piano(f,a,v,1.4)
s.sig+=env(3.0,4.8,8.6,10.6)*(.11*T(77.78,H)+.08*T(116.54,H)+.05*T(155.56,H))
# the crown
for f,a,v in [(466.16,4.0,.17),(622.25,4.6,.21),(587.33,5.5,.16),(466.16,6.3,.16),(392.0,7.1,.15),(415.30,7.9,.15)]: s.piano(f,a,v,2.3)
s.piano(77.78,4.55,.19,2.6); s.piano(103.83,7.9,.12,2.2)
# it closes again, as if nothing happened
s.sig+=n*.17*env(8.9,9.6,10.6,11.4)
for f,a,v in [(369.99,8.8,.13),(349.23,9.7,.14),(311.13,10.5,.13),(293.66,11.25,.12)]: s.piano(f,a,v,1.9)
s.save("statue.wav")

import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(27); t=s.t; T=s.tone; b=.6; H_=((1,1),(2,.4),(3,.16),(4,.05)); env=lambda a,c,d,e:sm(a,c,t)*(1-sm(d,e,t))
# a slow cello that is in no hurry (G, then a lean to C and back)
s.sig+=.13*T(98.0,H_)+.045*T(146.83,H_); s.sig+=env(2.2,3.4,5.2,6.2)*.06*T(130.81,H_)+env(9.6,10.6,11.2,11.95)*.05*T(123.47,H_)
# one soft note for each leaf that lands, a lazy tune wandering downhill
G=[(19.0,587.33),(19.8,493.88),(.5,587.33),(1.5,659.25),(2.5,587.33),(3.5,493.88),(4.5,523.25),(5.5,493.88),(6.25,440.0),(6.75,493.88),(7,440.0),(7.5,392.0),(8,440.0),(8.5,392.0),(9.0,329.63),(9.3,392.0),(9.6,369.99)]
for k,f in G: s.piano(f,(k*b)%DUR,.21 if k in (19.0,.5,2.5,4.5,7) else .16,1.7)
for k,f in [(0,196.0),(2,146.83),(4,164.81),(6,130.81),(8,146.83)]: s.piano(f,k*b+.02,.10,1.9)
# the one on the head: a small full stop. then nothing. then one dry note for the blink
s.piano(293.66,6.0,.24,1.1); s.piano(146.83,6.0,.11,1.4); s.piano(277.18,7.2,.12,.9)
# the wind does the work
g=env(7.95,8.7,8.9,10.1); s.sig+=g*(.17*s.noise(250,1100)*(.8+.2*np.sin(TAU*.75*t))+.05*s.noise(1500,4500))
for k,f in enumerate((293.66,392.0,440.0,493.88,587.33,659.25,783.99)): s.piano(f,8.2+k*.125,.085+.012*k,1.5)
# job done: a contented chord on the slow blink
for f,a in ((98.0,.16),(196.0,.10),(293.66,.12),(493.88,.16)): s.piano(f,10.2,a,2.3)
# dry leaves touching down
r=s.noise(1800,5200)
for k,_ in G: u=(t-(k*b)%DUR+.02)%DUR; s.sig+=.055*r*np.minimum(1,u/.02)*np.exp(-u/.07)
s.save("owl.wav")

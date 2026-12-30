import sys; sys.path[:0]=["../toolkit"]
from base import *
s=Score(130); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); C=((1,1),(2,.32),(3,.11))
# a quiet room: one warm open fifth that never stops
s.sig+=.075*T(73.42,C)+.045*T(110.0,C)+.016*T(220.0)
for f,a,v in [(587.33,.0,.13),(440.0,.75,.10)]: s.piano(f,a,v,2.6)
# the whale comes up: the cello rises under it
s.sig+=env(.9,2.3,3.6,5.2)*(.10*T(98.0,C)+.07*T(146.83,C)*(1+.08*np.sin(TAU*4.5*t))+.035*T(246.94,C))
for f,a,v in [(146.83,1.35,.17),(246.94,1.85,.13)]: s.piano(f,a,v,2.6)
# it breathes out
br=s.noise(500,3200)*sm(2.12,2.26,t)*np.exp(-np.maximum(0,t-2.26)/.42)*.13; s.sig+=br
for f,a,v in [(369.99,2.3,.19),(587.33,2.34,.16),(880.0,2.42,.09)]: s.piano(f,a,v,3.0)
# the long back rolls by, one step at a time
for f,a,v in [(783.99,3.2,.11),(739.99,3.85,.11),(659.25,4.5,.11),(587.33,5.1,.10)]: s.piano(f,a,v,2.3)
# the tail lifts
s.sig+=env(5.3,6.9,7.7,9.3)*(.085*T(123.47,C)+.07*T(185.0,C)*(1+.09*np.sin(TAU*5*t))+.04*T(293.66,C))
for f,a,v in [(246.94,5.55,.14),(369.99,5.95,.13),(587.33,6.35,.14),(739.99,6.8,.15),(880.0,7.25,.17),(493.88,7.27,.10)]: s.piano(f,a,v,2.8)
w=s.noise(900,5200)*(1+.6*np.sin(TAU*3*t)*np.sin(TAU*7*t)); s.sig+=w*env(5.5,6.2,6.9,8.3)*.016      # tea running off it
# and slips under
for f,a,v in [(659.25,8.2,.13),(493.88,8.65,.12),(329.63,9.05,.12)]: s.piano(f,a,v,2.4)
s.sig+=s.noise(180,900)*np.exp(-((t-9.25)/.30)**2)*.045
for f,a,v in [(73.42,9.35,.20),(146.83,9.37,.15),(220.0,9.4,.10)]: s.piano(f,a,v,3.2)
for f,a,v in [(369.99,10.1,.11),(440.0,10.75,.10),(554.37,11.4,.09)]: s.piano(f,a,v,2.6)
s.save("reverie.wav")

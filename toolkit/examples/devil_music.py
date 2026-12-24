import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(66); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.32),(3,.1))
A=np.array([pulse(x,.9,5.2,6.6,10.9) for x in t[::441]]); A=np.interp(t,t[::441],A); sw=A*np.abs(np.sin(TAU*(t-1.6)/4))
# a low, uneasy room; the cello leans in each time the mask swings away
s.sig+=.14*T(61.74)+.07*T(92.50,H); s.sig+=sw*(.12*T(123.47,H)+.08*T(130.81,((1,1),(2,.2))))
for f,a,v in [(246.94,.1,.17),(293.66,.75,.13),(261.63,1.6,.14)]: s.piano(f,a,v,2.0)
# small swing, then the first clear look
for f,a,v in [(246.94,2.6,.16),(369.99,3.6,.13)]: s.piano(f,a,v,1.7)
s.piano(493.88,4.45,.20,2.2); s.piano(123.47,4.5,.17,2.4); s.piano(440.0,5.1,.13,1.6)
s.piano(369.99,5.6,.12,1.5)
s.piano(587.33,6.45,.21,2.3); s.piano(98.0,6.5,.17,2.4); s.piano(493.88,7.1,.14,1.7)
for f,a,v in [(369.99,7.6,.12),(440.0,8.55,.15),(392.0,9.2,.13),(293.66,9.8,.14),(261.63,10.6,.13),(233.08,11.35,.12)]: s.piano(f,a,v,1.8)
s.save("devil.wav")

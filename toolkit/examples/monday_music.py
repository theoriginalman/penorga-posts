import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(31); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.3),(3,.08))
# heavy: low cello, a slow note that keeps falling back
s.sig+=.13*T(65.41); s.sig+=(1-env(3.4,6.0,8.8,11.0))*(.08*T(98.0,H)+.06*T(155.56,H))
for f,a,v in [(311.13,.2,.18),(293.66,1.1,.15),(261.63,2.0,.16)]: s.piano(f,a,v,2.0)
# the strokes start to part, one careful note each
for f,a,v in [(293.66,3.0,.13),(329.63,3.7,.15),(392.0,4.4,.16)]: s.piano(f,a,v,1.8)
# the light: the same chord turns from minor to major
s.sig+=env(4.2,6.4,8.6,10.8)*(.10*T(130.81,H)+.08*T(196.0,H)+.07*T(329.63,H))
for f,a,v in [(523.25,5.2,.21),(659.25,5.95,.20),(783.99,6.75,.19),(659.25,7.6,.16),(587.33,8.35,.15),(523.25,9.1,.15)]: s.piano(f,a,v,2.3)
s.piano(130.81,5.2,.15,2.5); s.piano(98.0,8.35,.11,2.3)
for f,a,v in [(392.0,9.9,.13),(349.23,10.7,.12)]: s.piano(f,a,v,1.9)
s.save("monday.wav")

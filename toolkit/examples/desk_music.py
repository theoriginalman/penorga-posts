import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(83); t=s.t; T=s.tone
env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.3),(3,.08))
s.sig+=.12*T(73.42)
s.sig+=env(.3,1.4,4.6,6.2)*(.08*T(146.83,H)+.05*T(220.0,H)); s.sig+=env(5.6,7.0,9.6,11.4)*(.08*T(116.54,H)+.05*T(174.61,H)+.04*T(233.08,H))
# he starts to say it, and stops
for f,a,v in [(440.0,.25,.2),(523.25,.85,.2),(587.33,1.35,.17)]: s.piano(f,a,v,1.8)
s.piano(146.83,.25,.13,2.2)
# starts again, gets one note further, and stops
for f,a,v in [(440.0,4.35,.18),(523.25,4.95,.19),(587.33,5.45,.18),(698.46,6.0,.2),(659.25,6.65,.16)]: s.piano(f,a,v,1.9)
s.piano(116.54,5.45,.12,2.2)
for f,a,v in [(466.16,9.6,.15),(440.0,10.3,.17),(349.23,11.05,.13)]: s.piano(f,a,v,2.0)
s.piano(110.0,10.3,.12,2.0)
# each letter that lands: a low note and the softest brush of paper
n=s.noise(900,3800)
for hit in (2.62,8.35):
    s.piano(293.66 if hit<5 else 233.08,hit,.13,1.0); s.piano(220.0 if hit<5 else 174.61,hit+.54,.12,1.2)
    for a,v,d in ((hit,.075,.05),(hit+.34,.04,.04),(hit+.54,.055,.07)): u=t-a; s.sig+=n*v*np.where(u>=0,np.minimum(1,u/.006)*np.exp(-np.clip(u,0,9)/d),0)
s.save("desk.wav")

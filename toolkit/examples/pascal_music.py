"""Warm slow piano and cello for the room; the wind, the sea and one far thunder, heard through glass, for outside."""
import sys; sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
s=Score(71); t=s.t; T=s.tone; E=sm(.3,5.2,t)*(1-sm(7.6,11.9,t))
swell=.5+.5*np.sin(TAU*2*t/DUR-1.2); gust=.6+.25*np.sin(TAU*3*t/DUR+.4)+.15*np.sin(TAU*7*t/DUR+1)
s.sig+=s.noise(60,420)*(.050+.26*E)*(.55+.45*swell)+s.noise(420,1100)*(.008+.075*E)*gust
s.sig+=s.noise(1800,5200)*.020*E                      # rain on the panes
h=np.clip(t-7.45,0,None); th=(1-np.exp(-h/.18))*np.exp(-h/1.15)*(1+.45*np.sin(TAU*3.1*h)*np.exp(-h/.8)); s.sig+=s.noise(28,120)*.42*th*(t>7.45)*(1-sm(11,11.9,t))
b=.85+.15*np.sin(TAU*2*t/DUR)
s.sig+=b*(.060*T(87.31,((1,1),(2,.5),(3,.22),(4,.08)))+.036*T(130.81,((1,1),(2,.35),(3,.12))))
s.sig+=(1-.75*E)*.022*T(220.0,((1,1),(2,.3)))+E*.036*T(73.42,((1,1),(2,.5),(3,.25)))
for f,a,v in [(174.61,.10,.20),(349.23,.10,.15),(440.0,1.15,.15),(392.0,2.20,.14),(261.63,3.10,.13),(146.83,4.10,.19),(349.23,4.10,.15),(329.63,5.15,.14),(293.66,6.15,.16),(116.54,6.15,.17),
              (220.0,7.60,.12),(130.81,8.35,.18),(329.63,8.35,.13),(349.23,9.35,.14),(392.0,10.25,.13),(261.63,11.1,.12),(87.31,.10,.16)]: s.piano(f,a,v,2.6)
s.save("pascal.wav")

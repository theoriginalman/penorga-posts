import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(126); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.3),(3,.09))
# rain that has almost stopped, far away
s.sig+=s.noise(1200,4200)*.018+s.noise(300,900)*.030
s.sig+=.09*T(73.42)+.045*T(110.0,H)
# two runs of water down the vein: small falling figures that land on the drop
for f,a,v in [(587.33,1.15,.10),(554.37,1.85,.11),(440.0,2.45,.12),(369.99,3.05,.19)]: s.piano(f,a,v,2.0)
for f,a,v in [(659.25,4.1,.11),(587.33,4.8,.12),(493.88,5.4,.13),(392.0,6.0,.21)]: s.piano(f,a,v,2.1)
s.piano(98.0,6.0,.15,2.8)
# the cello leans on one unresolved note and will not leave it
s.sig+=env(5.8,7.4,9.3,10.2)*(.085*T(98.0,H)+.075*T(196.0,H)*(1+.10*np.sin(TAU*5*t))+.05*T(277.18,H))
for f,a,v in [(554.37,7.1,.15),(554.37,8.0,.13),(554.37,8.85,.11)]: s.piano(f,a,v,2.4)
# it lets go, and the leaf comes home
for f,a,v in [(587.33,9.80,.21),(369.99,9.84,.13),(146.83,9.82,.17),(440.0,10.75,.13),(554.37,11.45,.09)]: s.piano(f,a,v,2.6)
s.sig+=env(9.7,10.5,11.0,11.95)*(.06*T(146.83,H)+.045*T(220.0,H))
s.save("linger.wav")

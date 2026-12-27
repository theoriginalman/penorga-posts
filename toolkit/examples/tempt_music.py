import sys; sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
# a polite tune that keeps being interrupted: tiptoe piano, one held cello note while the apple waits on the brink, then home
s=Score(127); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.32),(3,.10)); Q=lambda *n:[s.piano(*x) for x in n]
s.sig+=s.noise(200,900)*.012+.035*T(87.31,H)
# the cat is above such things
Q((349.23,.55,.17,1.8),(440.0,.95,.13,1.8),(523.25,1.35,.12,2.0),(174.61,.55,.13,2.4),(130.81,1.35,.09,2.4))
# but there it is
Q((493.88,1.9,.13,1.6),(466.16,2.45,.12,1.8),(116.54,2.45,.12,2.4))
# looking the other way while the paw goes for a walk
for f,a,v in [(261.63,3.55,.10),(277.18,3.95,.11),(293.66,4.35,.12),(311.13,4.72,.12),(329.63,5.0,.12)]: s.piano(f,a,v,.55); s.piano(f/2,a+.18,v*.6,.45)
Q((349.23,5.33,.20,2.0),(87.31,5.33,.15,2.6),(415.30,5.72,.09,1.6))
s.sig+=env(3.4,4.6,5.2,5.6)*.045*T(130.81,H)
# the push, and the long wait on the brink
Q((392.0,6.42,.18,1.2),(440.0,6.62,.15,1.2),(466.16,6.86,.13,1.4),(493.88,7.2,.12,1.6),(523.25,7.7,.11,2.2))
s.sig+=env(6.5,7.7,8.35,8.55)*(.085*T(65.41,H)+.075*T(130.81,H)*(1+.10*np.sin(TAU*5*t))+.05*T(233.08,H))
# apple on wood, and the soft bump on the floor
def roll(a,b,c,v,w): 
    e=env(a,b,b,c)*v; s.sig[:]+=s.noise(70,420)*e*(.62+.38*np.sin(TAU*w*t))
roll(6.42,6.6,8.0,.16,4); roll(9.6,9.95,11.6,.13,3)
def bump(at,v,f):
    L=int(.5*s.SR); u=np.arange(L)/s.SR; n=np.sin(TAU*f*u*(1-.25*u))*np.exp(-u/.055)+.35*np.sin(TAU*f*2.3*u)*np.exp(-u/.025); np.add.at(s.sig,(int(at*s.SR)+np.arange(L))%s.N,v*n*np.minimum(1,u/.002))
bump(8.92,.42,82.); bump(9.22,.13,92.); bump(5.34,.07,150.)
# nothing happened. then the next one arrives
Q((349.23,9.5,.19,2.2),(174.61,9.5,.14,2.6),(261.63,9.86,.10,2.0),(440.0,10.3,.12,1.8),(466.16,10.85,.11,1.8),(523.25,11.45,.10,2.0))
s.sig+=env(9.4,10.2,11.2,11.95)*(.05*T(87.31,H)+.04*T(174.61,H))
s.save("tempt.wav")

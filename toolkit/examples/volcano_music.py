import sys; sys.path[:0]=["../../toolkit","../toolkit"]
from base import *
# four small, polite notes, one for every puff; a held breath that tightens; the shout; then a slow walk back down to being calm
s=Score(41); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.34),(3,.12)); Q=lambda *n:[s.piano(*x) for x in n]
BLOW=5.55; hits=((1,BLOW,1.0),(.86,6.35,.9),(.92,7.0,.85),(.5,7.62,.7)); force=sum(a*sm(b,b+.10,t)*(1-sm(b+.25,b+d+.25,t)) for a,b,d in hits)
s.sig+=s.noise(50,240)*.035+.034*T(73.42)+.016*T(146.83,H)
# one, two, three, four
Q((293.66,.85,.17,1.9),(146.83,.85,.09,2.0)); Q((329.63,1.85,.17,1.9),(146.83,1.85,.09,2.0)); Q((349.23,2.85,.18,1.9),(146.83,2.85,.10,2.0)); Q((440.0,3.85,.19,2.4),(138.59,3.85,.12,2.4))
for c in (.85,1.85,2.85,3.85): s.sig+=np.where(t>c-.25,1,0)*sm(c-.25,c,t)*np.exp(-np.maximum(t-c,0)/.35)*.035*s.noise(200,900)
# the held breath
g=sm(4.3,BLOW,t)**1.6*(1-sm(BLOW-.04,BLOW+.12,t)); s.sig+=g*(.11*T(69.30,H)+.09*T(138.59,H)*(1+.25*np.sin(TAU*9*t))+.06*T(207.65,H)+.05*s.noise(90,420))
# the shout, tied to the fountain
s.sig+=force*(.17*s.noise(38,170)+.12*s.noise(150,620)+.035*s.noise(700,2600)); s.sig+=env(BLOW-.02,BLOW+.2,8.0,9.6)*(.085*T(73.42,H)+.06*T(110.0,H)+.05*T(146.83,H))
for a,b,_ in hits: Q((73.42,b,.26*a,2.6),(146.83,b+.01,.20*a,2.2),(220.0,b+.02,.12*a,2.0))
Q((587.33,5.57,.13,2.0),(698.46,6.37,.12,2.0),(659.26,7.02,.13,2.0))
# embers
k=s.rng.random(150)**.8*3.4+6.2; cr=np.zeros(s.N)
for c,a in zip(k,s.rng.random(150)): i=int(c*s.SR); n=int(.012*s.SR); cr[i:i+n]+=a*np.exp(-np.arange(n)/(.002*s.SR))
s.sig+=.05*cr*s.noise(900,4200)*6*env(6.0,6.6,8.6,10.0)
# calm again, and a last note that leans into "one"
Q((440.0,8.55,.14,2.4),(349.23,9.15,.14,2.4),(329.63,9.80,.13,2.4),(293.66,10.5,.13,2.8),(98.0,8.55,.13,2.8),(110.0,9.80,.12,2.8),(277.18,11.35,.09,1.8))
s.sig+=env(8.4,9.2,10.6,11.9)*(.045*T(98.0,H)+.035*T(196.0,H)); s.save("volcano.wav")

import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(23); t=s.t; T=s.tone
s.sig+=.17*T(110.0)+.05*T(164.81)
w=sm(1.2,3.4,t)*(1-sm(4.05,4.5,t)); s.sig+=w*(.16*T(110.0)+.11*T(277.18,((1,1),(2,.3)))+.08*T(329.63,((1,1),(2,.25))))
l=sm(7.0,8.4,t)*(1-sm(10.6,11.8,t)); s.sig+=l*(.13*T(92.5)+.08*T(220.0,((1,1),(2,.3))))
# left climbs, right comes down; both reach for the same A and stop one step short
for f,st in [(277.18,.2),(329.63,1.1),(369.99,1.9),(415.30,2.7)]: s.piano(f,st,.24,1.7)
for f,st in [(659.25,.65),(587.33,1.5),(554.37,2.3),(493.88,3.1)]: s.piano(f,st,.19,1.7)
s.piano(415.30,3.65,.17,.9); s.piano(493.88,3.65,.15,.9)
s.piano(164.81,4.85,.13,1.0); s.piano(146.83,4.95,.10,1.0)             # shells settle
for f,st,a in [(277.18,6.8,.2),(329.63,7.4,.2),(369.99,8.0,.17)]: s.piano(f,st,a,1.6)   # one looks out, alone
for f,st,a in [(659.25,9.0,.17),(587.33,9.6,.17),(554.37,10.2,.15)]: s.piano(f,st,a,1.6)   # then the other
s.piano(329.63,11.1,.17,1.7); s.piano(554.37,11.4,.13,1.7)
for f,st in [(110.0,.2),(82.41,2.7),(92.5,6.8),(92.5,9.0),(82.41,11.1)]: s.piano(f,st,.09,2.4)
s.save("snail.wav")

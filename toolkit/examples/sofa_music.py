import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(52); t=s.t; T=s.tone
s.sig+=.10*T(98.0)
def slide(a,b,f0,f1,amp):
    g=sm(a-.08,a+.12,t)*(1-sm(b-.05,b+.3,t)); f=f0*(f1/f0)**sm(a,b,t); ph=TAU*np.cumsum(f)/s.SR; return amp*g*(np.sin(ph)+.42*np.sin(2*ph)+.2*np.sin(3*ph)+.08*np.sin(4*ph))
# squashed together: two stubborn little notes
for f,st,a in [(392.0,.05,.18),(415.30,.38,.15),(392.0,.72,.18),(293.66,1.08,.15)]: s.piano(f,st,a,.6)
# the sofa grows in two pulls
s.sig+=slide(1.45,2.3,110,164.81,.20)+slide(2.62,3.5,164.81,246.94,.20)
for f,st in [(246.94,2.33),(392.0,3.53),(493.88,3.56),(587.33,3.6)]: s.piano(f,st,.17,1.6)
# bliss
c=sm(3.6,4.1,t)*(1-sm(4.9,5.3,t)); s.sig+=c*(.13*T(98.0)+.09*T(246.94,((1,1),(2,.25)))+.07*T(293.66,((1,1),(2,.25))))
s.piano(783.99,4.15,.14,1.5); s.piano(739.99,4.6,.11,1.4)
# five happy shuffles, a note each time he lands
for f,st in zip((293.66,329.63,369.99,392.0,493.88),(5.05,5.5,5.95,6.4,6.85)): s.piano(f*2,st,.10,.35); s.piano(f,st+.34,.23,.55); s.piano(98.0 if f<360 else 146.83,st+.34,.12,.5)
# the lean, warm for him, less so for her
w=sm(7.3,7.9,t)*(1-sm(9.3,10.2,t)); s.sig+=w*(.15*T(98.0)+.10*T(196.0,((1,1),(2,.3)))+.07*T(246.94,((1,1),(2,.25))))
for f,st,a in [(587.33,7.45,.2),(493.88,7.95,.18),(415.30,8.6,.15),(392.0,9.15,.17)]: s.piano(f,st,a,1.3)
s.sig+=slide(9.75,11.15,220,98,.17)
for f,st,a in [(293.66,11.2,.16),(369.99,11.55,.14)]: s.piano(f,st,a,.6)
s.save("sofa.wav")

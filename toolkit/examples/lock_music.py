import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(61); t=s.t; T=s.tone
s.sig+=.11*T(87.31)
pad=lambda a,b,c,d,fs,g:sum(g*(sm(a,b,t)*(1-sm(c,d,t)))*T(f,((1,1),(2,.28))) for f in fs)
# quiet, two notes that used to go together
s.piano(349.23,.1,.17,1.6); s.piano(440.0,.1,.13,1.6)
# the other key arrives, a note for every landing
for f,a in zip((523.25,587.33,659.25,698.46),(.90,1.34,1.78,2.22)): s.piano(f,a+.36,.2,.7); s.piano(f/4,a+.36,.10,.5)
# it springs open
for i,f in enumerate((349.23,440.0,523.25,698.46,880.0)): s.piano(f,2.6+i*.075,.24,2.0)
s.sig+=pad(2.6,3.0,4.3,5.0,(174.61,261.63,329.63),.09)
for f,a in ((880.0,3.3),(783.99,3.75)): s.piano(f,a,.15,1.2)
# and the key goes away again
for f,a in zip((659.25,587.33,523.25,466.16),(4.75,5.17,5.59,6.01)): s.piano(f,a+.36,.19-.03*(a>5.3),.7); s.piano(f/4,a+.36,.09,.5)
s.sig+=pad(6.2,7.0,8.8,9.8,(146.83,220.0),.10)
s.piano(698.46,7.15,.15,1.2)                      # hello?
for f,a in ((440.0,8.15),(392.0,8.6),(349.23,9.1),(293.66,9.5)): s.piano(f,a,.18,1.5)
s.piano(523.25,10.2,.17,.6); s.piano(698.46,10.36,.17,.8)   # just checking
s.piano(174.61,11.05,.2,.9); s.piano(261.63,11.45,.11,1.0)
s.save("lock.wav")

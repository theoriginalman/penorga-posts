import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(41); t=s.t; T=s.tone
s.sig+=.10*T(98.0)
# a small, tired procession tune (original), oom-pah underneath
for k,(b,c) in enumerate([(98.0,(246.94,293.66)),(98.0,(246.94,293.66)),(130.81,(261.63,329.63)),(146.83,(261.63,369.99))]):
    s.piano(b,.0+k*1.0+.02,.17,1.0); [s.piano(n,.5+k*1.0,.085,.6) for n in c]
for f,st,a in [(587.33,.02,.2),(587.33,.52,.13),(659.25,.77,.13),(493.88,1.02,.2),(587.33,1.52,.17),(783.99,2.02,.21),(739.99,2.52,.16),(659.25,2.77,.15),(587.33,3.02,.2),(659.25,3.55,.16)]: s.piano(f,st,a,.9)
# the question hangs in the air, then the sigh lets the whole tune sag
s.piano(739.99,4.05,.17,1.4)
br=sm(4.95,5.25,t)*(1-sm(6.2,7.1,t)); s.sig+=.085*br*(.75+.25*np.sin(TAU*9*t))*s.noise(350,1700)
sl=pulse; g=sm(4.95,5.2,t)*(1-sm(6.7,7.3,t)); ph=TAU*np.cumsum(196*2**(-(7/12)*sm(5.0,6.9,t)))/s.SR; s.sig+=.20*g*(np.sin(ph)+.45*np.sin(2*ph)+.2*np.sin(3*ph))
for f,st,a in [(98.0,7.2,.16),(233.08,7.2,.08),(293.66,7.2,.08)]: s.piano(f,st,a,1.4)
# two sideways looks: two dry little notes
s.piano(466.16,7.65,.17,.5); s.piano(440.0,8.4,.17,.5)
for f,st,a,d in [(392.0,9.75,.17,1.0),(369.99,10.2,.15,1.0),(392.0,10.65,.16,1.3),(98.0,10.65,.15,1.4),(246.94,10.65,.07,1.2)]: s.piano(f,st,a,d)
s.save("pug.wav")

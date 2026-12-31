import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(97); t=s.t; T=s.tone; r=np.random.default_rng(3); key=lambda *k:np.interp(t,[a for a,_ in k],[b for _,b in k]); S=lambda a,b:sm(a,b,t)
# two voices: the circle's and the square's. The light moves from one to the other, then both are heard together
sweep=S(2.5,5.0); A=(1-sweep)+S(6.1,7.7); B=sweep*(1-S(8.9,11.2)); A=np.clip(A,0,1)
s.sig+=s.noise(90,380)*.020*(1+.3*np.sin(TAU*2*t/DUR))+s.noise(1000,3200)*.005
s.sig+=(.88+.12*np.sin(TAU*2*t/DUR))*(.062*T(82.41,((1,1),(2,.5),(3,.2)))+.035*T(123.47,((1,1),(2,.3))))
s.sig+=A*(.046*T(164.81,((1,1),(2,.30),(3,.06)))+.034*T(246.94,((1,1),(2,.22))))
s.sig+=B*(.042*T(196.0,((1,1),(3,.34),(5,.13)))+.030*T(293.66,((1,1),(3,.25))))
# the light sweeping over the plaster
s.sig+=s.noise(300,1500)*.030*S(2.5,3.6)*(1-S(4.0,5.2))
P=[(329.63,.10,.16),(392.0,.85,.13),(493.88,1.60,.15), (440.0,3.0,.12),(415.3,3.75,.12), (293.66,5.0,.16),(392.0,5.55,.13),
   (329.63,6.6,.14),(493.88,7.15,.14),(587.33,7.7,.19),(329.63,7.72,.15),(164.81,7.7,.20),(739.99,8.4,.12), (493.88,9.4,.13),(392.0,10.3,.12),(369.99,11.15,.11),(82.41,.10,.17),(98.0,5.0,.17)]
for f,a,v in P: s.piano(f,a,v,2.8)
s.save("stone.wav")

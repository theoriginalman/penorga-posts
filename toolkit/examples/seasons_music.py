import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(44); t=s.t; T=s.tone; r=np.random.default_rng(3); env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); spring=np.maximum(1-sm(2.2,3.6,t),sm(10.6,11.9,t)); summer=env(2.3,3.6,4.9,6.2); autumn=env(4.9,6.3,7.8,9.0); winter=env(7.9,9.2,10.4,11.6)
# one low floor all year, and the air outside changing with the seasons
s.sig+=(.85+.15*np.sin(TAU*2*t/DUR))*(.062*T(65.41,((1,1),(2,.5),(3,.2)))+.044*T(98.0,((1,1),(2,.35),(3,.12))))
s.sig+=s.noise(500,2400)*(.013*spring+.018*summer+.034*autumn)*(1+.45*np.sin(TAU*5*t/DUR+1))+s.noise(120,480)*(.020+.050*winter+.018*autumn)*(1+.3*np.sin(TAU*3*t/DUR))
s.sig+=spring*(.040*T(130.81,((1,1),(2,.4)))+.034*T(164.81,((1,1),(2,.35))))+summer*(.046*T(130.81,((1,1),(2,.45),(3,.2)))+.040*T(164.81,((1,1),(2,.4)))+.032*T(246.94,((1,1),(2,.25))))+autumn*(.048*T(110.0,((1,1),(2,.5),(3,.25)))+.040*T(130.81,((1,1),(2,.4)))+.030*T(164.81,((1,1),(2,.3))))+winter*(.030*T(87.31,((1,1),(2,.4)))+.022*T(261.63,((1,1),))+.018*T(392.0,((1,1),)))
# birds, crickets, leaves
for a,f0,n in [(.25,2900,3),(1.05,3300,4),(1.9,2700,3),(11.25,3100,3)]:
    for j in range(n):
        L=int(.08*s.SR); tt=np.arange(L)/s.SR; f=f0*(1+.10*(j%2))+800*np.sin(np.pi*tt/.08)*(1 if j%2 else -.5); np.add.at(s.sig,(int((a+j*.13)*s.SR)+np.arange(L))%s.N,.015*np.sin(TAU*np.cumsum(f)/s.SR)*np.sin(np.pi*tt/.08)**2)
s.sig+=summer*.0065*np.sin(TAU*4300*t)*(np.maximum(0,np.sin(TAU*24*t))**2)*(np.maximum(0,np.sin(TAU*(17/12.)*t))**.5)
for k in range(110):
    a=r.uniform(6.4,9.0); L=int(r.uniform(.01,.04)*s.SR); x=r.normal(size=L); x=(x-np.convolve(x,np.ones(6)/6,"same"))*np.hanning(L); np.add.at(s.sig,(int(a*s.SR)+np.arange(L))%s.N,x/np.abs(x).max()*r.uniform(.008,.026)*math.sin(np.pi*(a-6.4)/2.6))
# the same small tune, told four times, each season in its own colour
for f,a,v in [(329.63,.10,.15),(392.0,.70,.14),(523.25,1.30,.16),(493.88,2.10,.13), (329.63,3.10,.15),(392.0,3.70,.15),(659.26,4.30,.17),(587.33,5.00,.14), (329.63,6.00,.15),(440.0,6.60,.15),(523.25,7.20,.16),(392.0,8.00,.13), (329.63,9.10,.12),(392.0,9.80,.09),(523.25,10.6,.10),(587.33,11.3,.11), (130.81,.10,.16),(130.81,3.10,.16),(110.0,6.00,.17),(87.31,9.10,.16)]: s.piano(f,a,v,2.6)
s.save("seasons.wav")

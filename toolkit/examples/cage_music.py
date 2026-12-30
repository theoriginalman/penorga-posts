import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(63); t=s.t; T=s.tone; r=np.random.default_rng(7); env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); S=env(.9,2.9,8.0,10.3)
s.sig+=s.noise(110,420)*.024*(1+.3*np.sin(TAU*2*t/DUR))+s.noise(1200,3600)*.006      # an empty room
s.sig+=(.85+.15*np.sin(TAU*2*t/DUR))*(.060*T(82.41,((1,1),(2,.5),(3,.2)))+.040*T(123.47,((1,1),(2,.35),(3,.1))))
s.sig+=(1-S)*.026*T(196.0,((1,1),(2,.3)))+S*(.050*T(164.81,((1,1),(2,.5),(3,.25),(4,.1)))+.044*T(207.65,((1,1),(2,.4),(3,.15)))+.036*T(246.94,((1,1),(2,.35),(3,.1))))
s.sig+=env(3.4,5.4,7.2,9.2)*(.014*T(659.26,((1,1),(2,.2)))+.011*T(830.61,((1,1),)))
def chime(f,a,v):      # thin metal, as each part of the cage turns to gold
    L=int(2.6*s.SR); tt=np.arange(L)/s.SR; x=sum(k*np.sin(TAU*f*m*tt+p)*np.exp(-tt/d) for m,k,d,p in ((1,1,.9,0),(2.01,.35,.5,1),(3.02,.18,.28,2),(4.7,.10,.14,0)))*np.minimum(1,tt/.004)*np.minimum(1,(2.6-tt)/.3); np.add.at(s.sig,(int(a*s.SR)+np.arange(L))%s.N,v*x)
for f,a,v in [(830.61,2.2,.022),(987.77,3.1,.024),(1244.5,4.0,.026),(1318.5,4.9,.026),(1661.2,5.8,.022)]: chime(f,a,v)
# far-off birdsong, only while the sun is in: the one that left
for a,n,f0,g in [(3.55,4,2850,.012),(5.35,5,3150,.013),(7.05,3,2700,.010)]:
    for j in range(n):
        L=int(.09*s.SR); tt=np.arange(L)/s.SR; f=f0*(1+.07*math.sin(j*2.1))+700*np.sin(np.pi*tt/.09)*(1 if j%2 else -.4); np.add.at(s.sig,(int((a+j*.15)*s.SR)+np.arange(L))%s.N,g*np.sin(TAU*np.cumsum(f)/s.SR)*np.sin(np.pi*tt/.09)**2)
for f,a,v in [(329.63,.15,.15),(392.0,1.10,.12),(415.3,2.2,.15),(493.88,3.1,.15),(659.26,4.0,.17),(622.25,4.9,.15),(493.88,5.8,.15),(554.37,6.6,.15),(415.3,7.4,.15),(369.99,8.2,.14),(329.63,9.0,.15),(392.0,10.0,.12),(369.99,11.0,.11),(82.41,.15,.16),(110.0,4.0,.16),(123.47,7.4,.15),(82.41,9.0,.15)]: s.piano(f,a,v,2.6)
s.save("cage.wav")

import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(77); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t))
z=np.load("fire.npz"); m=z["T"].reshape(len(z["T"]),-1).sum(1)/200.; m=m[:360]; m=m/m.max(); fire=np.interp(t*30,np.arange(361),np.r_[m,m[0]]); fire=np.convolve(np.pad(fire,2205,"wrap"),np.ones(4411)/4411,"valid")
# wind over the plain, all the way round
gust=.60+.25*np.sin(TAU*2*t/DUR+1)+.15*np.sin(TAU*5*t/DUR); s.sig+=s.noise(140,620)*.075*gust*(1-.35*fire)+s.noise(700,1500)*.016*gust
s.sig+=(.85+.15*np.sin(TAU*3*t/DUR))*(.075*T(65.41,((1,1),(2,.5),(3,.25),(4,.1)))+.045*T(98.0,((1,1),(2,.35),(3,.12))))
# the fire: a low roar and crackle that follow the real flames
s.sig+=fire**1.2*(s.noise(45,240)*.17+s.noise(300,1400)*.045)
r=np.random.default_rng(5)
for k in range(420):
    a=r.uniform(1.2,11.2); g=float(np.interp(a*30,np.arange(360),m)); g=max(g,.10*float(sm(1.1,3.,a)*(1-sm(9.8,11,a))))
    if r.random()>g*1.1: continue
    L=int(r.uniform(.004,.022)*s.SR); x=r.normal(size=L)*np.exp(-np.arange(L)/(L*.28)); x=np.convolve(x,np.ones(int(r.integers(1,5))),"same"); np.add.at(s.sig,(int(a*s.SR)+np.arange(L))%s.N,x/np.abs(x).max()*r.uniform(.03,.13)*(.4+.6*g))
# cello underneath, rising with the flames, and the piano: one note as each window catches
s.sig+=env(3.6,6.2,8.4,10.6)*(.075*T(130.81,((1,1),(2,.55),(3,.35),(4,.18),(5,.09)))+.055*T(155.56,((1,1),(2,.5),(3,.28),(4,.12)))+.040*T(196.0,((1,1),(2,.4),(3,.18))))
s.sig+=env(5.2,7.0,8.2,9.6)*.030*T(207.65,((1,1),(2,.4),(3,.2)))
for f,a,v in [(261.63,1.05,.16),(311.13,1.92,.15),(392.0,2.75,.16),(415.3,3.65,.16),(392.0,4.6,.17),(130.81,4.6,.20),(311.13,5.7,.16),(523.25,6.6,.17),(103.83,6.6,.22),(466.16,7.6,.15),(392.0,8.6,.15),(311.13,9.6,.14),(293.66,10.6,.13),(65.41,11.6,.15),(196.0,.1,.10)]: s.piano(f,a,v,2.5)
s.save("fortress.wav")

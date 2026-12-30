import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(52); t=s.t; T=s.tone; r=np.random.default_rng(4); env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); lit=env(3.2,4.8,8.3,9.1)
gust=.62+.25*np.sin(TAU*2*t/DUR-.6)+.13*np.sin(TAU*5*t/DUR)
s.sig+=s.noise(130,560)*.060*gust*(1-.45*lit)+s.noise(700,2600)*.016*gust
s.sig+=(.85+.15*np.sin(TAU*3*t/DUR))*(.062*T(73.42,((1,1),(2,.5),(3,.2)))+.040*T(110.0,((1,1),(2,.35),(3,.12))))*(1-.25*lit)
s.sig+=(1-env(2.8,4.4,8.6,10.2))*.026*T(174.61,((1,1),(2,.3)))
s.sig+=lit*(.052*T(146.83,((1,1),(2,.5),(3,.25),(4,.1)))+.046*T(185.0,((1,1),(2,.4),(3,.15)))+.036*T(220.0,((1,1),(2,.35))))
def box(f,a,v):      # small music box, a little out of tune, heard from outside
    L=int(2.2*s.SR); tt=np.arange(L)/s.SR; f*=1+r.normal(0,.0012); x=(np.sin(TAU*f*tt)*np.exp(-tt/.75)+.32*np.sin(TAU*f*2.76*tt)*np.exp(-tt/.16)+.12*np.sin(TAU*f*5.4*tt)*np.exp(-tt/.05))*np.minimum(1,tt/.002)*np.minimum(1,(2.2-tt)/.2); np.add.at(s.sig,(int(a*s.SR)+np.arange(L))%s.N,v*x)
for f,a,v in [(739.99,4.30,.050),(880.0,4.72,.052),(1174.66,5.14,.060),(1108.73,5.56,.052),(880.0,5.98,.054),(987.77,6.40,.054),(739.99,6.82,.056),(659.26,7.24,.050),(739.99,7.66,.054),(587.33,8.08,.050)]: box(f,a,v)
for f,a,v in [(293.66,.20,.15),(349.23,1.25,.13),(220.0,2.30,.13),(146.83,4.30,.18),(196.0,5.98,.15),(220.0,7.24,.15),(146.83,8.95,.17),(349.23,9.60,.12),(329.63,10.4,.12),(261.63,11.2,.11),(73.42,.20,.16)]: s.piano(f,a,v,2.6)
# the switch
L=int(.03*s.SR); s.sig[int(8.40*s.SR):int(8.40*s.SR)+L]+=.10*r.normal(size=L)*np.exp(-np.arange(L)/(.004*s.SR))
s.save("house.wav")

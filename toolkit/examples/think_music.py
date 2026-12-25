import sys; sys.path.insert(0,"../toolkit")
from base import *
s=Score(52); t=s.t; T=s.tone; env=lambda a,b,c,d:sm(a,b,t)*(1-sm(c,d,t)); H=((1,1),(2,.3),(3,.08))
# thoughts that will not stop: quick small notes going round and round
s.sig+=.09*T(73.42); s.sig+=(1-env(5.0,6.0,9.6,11.2))*(.06*T(110.0,H)+.045*T(174.61,H))
pat=(293.66,349.23,440.0,415.30,349.23,466.16,440.0,329.63); a=0.; i=0
while a<5.05: s.piano(pat[i%8]*(2 if i%5==3 else 1),a,.075+.065*min(1,a/4),.55); a+=.27-.016*a; i+=1
# the thread touches: everything stops for a breath
s.piano(73.42,5.3,.24,2.8); s.piano(587.33,5.34,.17,2.6)
# a heartbeat under a slow, simple tune
for k in range(4):
    for d,v in ((.12,.20),(.36,.13)): u=t-(5.3+k+d); s.sig+=v*np.where(u>=0,np.minimum(1,u/.012)*np.exp(-np.clip(u,0,9)/.10)*np.sin(TAU*52*u),0)
s.sig+=env(5.4,6.8,9.0,10.8)*(.10*T(146.83,H)+.07*T(220.0,H)+.06*T(369.99,H))
for f,a,v in [(369.99,6.3,.19),(440.0,7.1,.18),(587.33,7.9,.19),(554.37,8.7,.15),(440.0,9.4,.14)]: s.piano(f,a,v,2.3)
s.piano(98.0,7.9,.12,2.3)
# and the thoughts start creeping back
for f,a,v in [(293.66,10.1,.06),(349.23,10.5,.06),(440.0,10.85,.065),(415.30,11.17,.07),(349.23,11.46,.07),(329.63,11.74,.075)]: s.piano(f,a,v,.6)
s.save("think.wav")

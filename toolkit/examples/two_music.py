import numpy as np, wave
SR=44100; DUR=12.0; N=int(SR*DUR); t=np.arange(N)/SR
def q(f): return round(f*DUR)/DUR
rng=np.random.default_rng(77); p=2*np.pi*t/DUR
sig=np.zeros(N)
def tone(f,h): f=q(f); return sum(a*np.sin(2*np.pi*f*k*t) for k,a in h)
# plain, steady low cello (A2) with a soft fifth
sig+=0.20*tone(73.42,[(1,1),(2,.5),(3,.26),(4,.12),(5,.05)])
sig+=0.05*(tone(110.0,[(1,1),(2,.2)])+tone(146.83,[(1,1),(2,.15)]))
def piano(f,start,amp,dec=2.0):
    L=int(6.0*SR); tt=np.arange(L)/SR
    n=sum(a*np.exp(-tt/(dec/k**0.8))*np.sin(2*np.pi*f*k*tt) for k,a in [(1,1),(2,.34),(3,.1),(4,.03)])
    n*=np.minimum(1,tt/0.008)*amp
    np.add.at(sig,(int(start*SR)+np.arange(L))%N,n)
# one note as each petal lets go (every 2 s), a very soft low note as it lands 8 s later
def sm(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
w=sm(3.4,5.4,t)*(1-sm(8.6,10.6,t))      # warmth while they lean together
sig+=0.28*w*tone(73.42,[(1,1),(2,.5),(3,.25),(4,.1)])+0.15*w*tone(146.83,[(1,1),(2,.35),(3,.1)])+0.11*w*tone(185.0,[(1,1),(2,.3)])
# one step of melody each time the bird lands beside its friend
for f,st,am in [(293.66,0.1,.17),(329.63,1.45,.25),(369.99,2.4,.26),(440.0,3.4,.28),(587.33,4.7,.27),(554.37,5.6,.23),(493.88,6.4,.24),(440.0,7.2,.24),(369.99,8.1,.23),(440.0,9.75,.2),(369.99,10.5,.2),(329.63,11.25,.19)]: piano(f,st,am,1.9)
for f,st,am in [(369.99,4.72,.16),(329.63,5.62,.13),(293.66,6.42,.14),(369.99,7.22,.12),(293.66,8.12,.13),(146.83,1.45,.07),(146.83,3.4,.09),(98.0,6.4,.09),(110.0,9.75,.07)]: piano(f,st,am,2.2)
def bandnoise(lo,hi):
    s=rng.normal(size=N//2+1)+1j*rng.normal(size=N//2+1); fr=np.fft.rfftfreq(N,1/SR); s*=((fr>lo)&(fr<hi))
    x=np.fft.irfft(s,N); return x/np.abs(x).max()

tt=np.arange(int(2.4*SR))/SR; ir=rng.normal(size=tt.size)*np.exp(-tt/0.9)
irp=np.zeros(N); irp[:ir.size]=ir
wet=np.fft.irfft(np.fft.rfft(sig)*np.fft.rfft(irp),N); wet*=np.abs(sig).max()/np.abs(wet).max()
sig=0.78*sig+0.32*wet; sig/=np.abs(sig).max()/0.85
print("seam",abs(sig[0]-sig[-1]))
w=wave.open("two_score.wav","wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
w.writeframes((sig*32767).astype(np.int16).tobytes()); w.close()

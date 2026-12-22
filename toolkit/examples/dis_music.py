import numpy as np, wave
SR=44100; DUR=12.0; N=int(SR*DUR); t=np.arange(N)/SR
def q(f): return round(f*DUR)/DUR
rng=np.random.default_rng(99); p=2*np.pi*t/DUR
sig=np.zeros(N)
def tone(f,h): f=q(f); return sum(a*np.sin(2*np.pi*f*k*t) for k,a in h)
# plain, steady low cello (A2) with a soft fifth
sig+=0.36*tone(73.42,[(1,1),(2,.5),(3,.26),(4,.12),(5,.05)])
sig+=0.12*(tone(110.0,[(1,1),(2,.2)])+tone(146.83,[(1,1),(2,.15)]))
def piano(f,start,amp,dec=2.0):
    L=int(6.0*SR); tt=np.arange(L)/SR
    n=sum(a*np.exp(-tt/(dec/k**0.8))*np.sin(2*np.pi*f*k*tt) for k,a in [(1,1),(2,.34),(3,.1),(4,.03)])
    n*=np.minimum(1,tt/0.008)*amp
    np.add.at(sig,(int(start*SR)+np.arange(L))%N,n)
# one note as each petal lets go (every 2 s), a very soft low note as it lands 8 s later
def sm(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
# the cello tightens as the thread does, trembles while it holds, and lets go with it
pull=sm(0.5,3.3,t)*(1-sm(6.4,8.0,t)); hold=sm(2.9,3.4,t)*(1-sm(6.3,6.9,t))
trem=1-0.22*hold*(0.5+0.5*np.sin(2*np.pi*7*t))
sig+=0.24*pull*trem*tone(220.0,[(1,1),(2,.4),(3,.16),(4,.06)])
sig+=0.17*pull**2*trem*tone(233.08,[(1,1),(2,.32),(3,.1)])
sig+=0.10*hold*trem*tone(293.66,[(1,1),(2,.3)])
for f,st,am in [(293.66,0.15,.2),(220.0,3.2,.2),(220.0,4.8,.17),(349.23,6.7,.27),(329.63,7.9,.26),(293.66,9.1,.26),(220.0,10.4,.2)]:
    piano(f,st,am,2.0); piano(f/2,st,am*.22,2.4)
def bandnoise(lo,hi):
    s=rng.normal(size=N//2+1)+1j*rng.normal(size=N//2+1); fr=np.fft.rfftfreq(N,1/SR); s*=((fr>lo)&(fr<hi))
    x=np.fft.irfft(s,N); return x/np.abs(x).max()

tt=np.arange(int(2.4*SR))/SR; ir=rng.normal(size=tt.size)*np.exp(-tt/0.9)
irp=np.zeros(N); irp[:ir.size]=ir
wet=np.fft.irfft(np.fft.rfft(sig)*np.fft.rfft(irp),N); wet*=np.abs(sig).max()/np.abs(wet).max()
sig=0.78*sig+0.32*wet; sig/=np.abs(sig).max()/0.85
print("seam",abs(sig[0]-sig[-1]))
w=wave.open("dis_score.wav","wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
w.writeframes((sig*32767).astype(np.int16).tobytes()); w.close()

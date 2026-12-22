import numpy as np, wave
SR=44100; DUR=12.0; N=int(SR*DUR); t=np.arange(N)/SR
def q(f): return round(f*DUR)/DUR
rng=np.random.default_rng(111); p=2*np.pi*t/DUR
sig=np.zeros(N)
def tone(f,h): f=q(f); return sum(a*np.sin(2*np.pi*f*k*t) for k,a in h)
# plain, steady low cello (A2) with a soft fifth
sig+=0.22*tone(98.0,[(1,1),(2,.5),(3,.26),(4,.12),(5,.05)])
sig+=0.05*(tone(146.83,[(1,1),(2,.2)])+tone(196.0,[(1,1),(2,.15)]))
def piano(f,start,amp,dec=2.0):
    L=int(6.0*SR); tt=np.arange(L)/SR
    n=sum(a*np.exp(-tt/(dec/k**0.8))*np.sin(2*np.pi*f*k*tt) for k,a in [(1,1),(2,.34),(3,.1),(4,.03)])
    n*=np.minimum(1,tt/0.008)*amp
    np.add.at(sig,(int(start*SR)+np.arange(L))%N,n)
# one note as each petal lets go (every 2 s), a very soft low note as it lands 8 s later
def bandnoise(lo,hi):
    s=rng.normal(size=N//2+1)+1j*rng.normal(size=N//2+1); fr=np.fft.rfftfreq(N,1/SR); s*=((fr>lo)&(fr<hi))
    x=np.fft.irfft(s,N); return x/np.abs(x).max()

def sm(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
c=sm(1.5,4.3,t)*(1-sm(9.0,11.3,t))
# rain, a little softer once the leaf is overhead
sig+=(0.055-0.028*c)*bandnoise(900,5200)
# warm cello arrives with the leaf
sig+=0.30*c*tone(98.0,[(1,1),(2,.5),(3,.24),(4,.1)])+0.17*c*tone(146.83,[(1,1),(2,.35),(3,.12)])+0.13*c*tone(246.94,[(1,1),(2,.3),(3,.08)])
for f,st,am in [(329.63,0.2,.24),(293.66,1.5,.22),(392.0,4.2,.3),(493.88,5.4,.28),(440.0,6.6,.26),(392.0,7.8,.26),(329.63,9.3,.23),(246.94,10.7,.22)]:
    piano(f,st,am,2.0); piano(f/2,st,am*.22,2.4)
tt=np.arange(int(2.4*SR))/SR; ir=rng.normal(size=tt.size)*np.exp(-tt/0.9)
irp=np.zeros(N); irp[:ir.size]=ir
wet=np.fft.irfft(np.fft.rfft(sig)*np.fft.rfft(irp),N); wet*=np.abs(sig).max()/np.abs(wet).max()
sig=0.78*sig+0.32*wet; sig/=np.abs(sig).max()/0.85
print("seam",abs(sig[0]-sig[-1]))
w=wave.open("sol_score.wav","wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
w.writeframes((sig*32767).astype(np.int16).tobytes()); w.close()

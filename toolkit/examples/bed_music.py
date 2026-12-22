import numpy as np, wave
SR=44100; DUR=12.0; N=int(SR*DUR); t=np.arange(N)/SR
def q(f): return round(f*DUR)/DUR
rng=np.random.default_rng(77); p=2*np.pi*t/DUR
sig=np.zeros(N)
def tone(f,h): f=q(f); return sum(a*np.sin(2*np.pi*f*k*t) for k,a in h)
# plain, steady low cello (A2) with a soft fifth
sig+=0.5*tone(82.41,[(1,1),(2,.5),(3,.26),(4,.12),(5,.05)])
sig+=0.12*(tone(123.47,[(1,1),(2,.2)])+tone(164.81,[(1,1),(2,.15)]))
def piano(f,start,amp,dec=2.0):
    L=int(6.0*SR); tt=np.arange(L)/SR
    n=sum(a*np.exp(-tt/(dec/k**0.8))*np.sin(2*np.pi*f*k*tt) for k,a in [(1,1),(2,.34),(3,.1),(4,.03)])
    n*=np.minimum(1,tt/0.008)*amp
    np.add.at(sig,(int(start*SR)+np.arange(L))%N,n)
# one note as each petal lets go (every 2 s), a very soft low note as it lands 8 s later
# left lamp plays the low voice, right lamp answers; never together
mel=[(329.63,0.25),(392.0,1.45),(493.88,3.25),(440.0,4.45),(329.63,6.25),(293.66,7.45),(392.0,9.25),(369.99,10.45)]
for f,st in mel:
    piano(f,st,0.30,1.1)
    piano(f/2,st,0.06,1.4)
def bandnoise(lo,hi):
    s=rng.normal(size=N//2+1)+1j*rng.normal(size=N//2+1); fr=np.fft.rfftfreq(N,1/SR); s*=((fr>lo)&(fr<hi))
    x=np.fft.irfft(s,N); return x/np.abs(x).max()

tt=np.arange(int(2.4*SR))/SR; ir=rng.normal(size=tt.size)*np.exp(-tt/0.9)
irp=np.zeros(N); irp[:ir.size]=ir
wet=np.fft.irfft(np.fft.rfft(sig)*np.fft.rfft(irp),N); wet*=np.abs(sig).max()/np.abs(wet).max()
sig=0.78*sig+0.32*wet; sig/=np.abs(sig).max()/0.85
print("seam",abs(sig[0]-sig[-1]))
w=wave.open("bed_score.wav","wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
w.writeframes((sig*32767).astype(np.int16).tobytes()); w.close()

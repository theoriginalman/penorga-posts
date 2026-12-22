import numpy as np, wave
SR=44100; DUR=12.0; N=int(SR*DUR); t=np.arange(N)/SR
def q(f): return round(f*DUR)/DUR
rng=np.random.default_rng(31); p=2*np.pi*t/DUR
sig=np.zeros(N)
def tone(f,h): f=q(f); return sum(a*np.sin(2*np.pi*f*k*t) for k,a in h)
# plain, steady low cello (A2) with a soft fifth
sig+=0.24*tone(73.42,[(1,1),(2,.5),(3,.26),(4,.12),(5,.05)])
sig+=0.05*(tone(110.0,[(1,1),(2,.2)])+tone(146.83,[(1,1),(2,.15)]))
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
P=sm(1.0,6.0,t)**1.4*(1-sm(6.12,6.2,t)); hold=1-.8*sm(5.9,5.97,t)*(1-sm(6.2,6.25,t))
trem=1-.30*(.5+.5*np.sin(2*np.pi*9*t))
# pressure: cello tightens and trembles with the kettle, water simmers
sig+=.30*P*hold*trem*tone(146.83,[(1,1),(2,.45),(3,.2),(4,.08)])+.24*P**1.6*hold*trem*tone(155.56,[(1,1),(2,.4),(3,.16)])+.17*P**2*hold*trem*tone(220.0,[(1,1),(2,.3),(3,.1)])
sig+=.045*P*hold*(1-.4*(.5+.5*np.sin(2*np.pi*9*t)))*bandnoise(300,1400)
# release: a long soft breath of steam and one open chord
rel=sm(6.18,6.32,t)*np.exp(-np.maximum(t-6.3,0)/1.0)*(1-sm(9.5,11,t)); sig+=.17*rel*bandnoise(700,4200)
calm=sm(6.2,7.4,t)*(1-sm(10.2,11.8,t)); sig+=.20*calm*tone(73.42,[(1,1),(2,.5),(3,.2)])+.11*calm*tone(185.0,[(1,1),(2,.3)])
for i,(f,am) in enumerate([(73.42,.2),(146.83,.26),(220.0,.24),(369.99,.26),(440.0,.22),(587.33,.24)]): piano(f,6.21+.035*i,am,2.6)
for f,st,am in [(293.66,.2,.17),(329.63,1.3,.17),(349.23,2.4,.18),(392.0,3.4,.19),(415.3,4.3,.2),(440.0,5.0,.2),(466.16,5.55,.2),(554.37,8.0,.2),(440.0,8.9,.22),(369.99,9.8,.2),(293.66,10.8,.18)]: piano(f,st,am,1.9)
tt=np.arange(int(2.4*SR))/SR; ir=rng.normal(size=tt.size)*np.exp(-tt/0.9)
irp=np.zeros(N); irp[:ir.size]=ir
wet=np.fft.irfft(np.fft.rfft(sig)*np.fft.rfft(irp),N); wet*=np.abs(sig).max()/np.abs(wet).max()
sig=0.78*sig+0.32*wet; sig/=np.abs(sig).max()/0.85
print("seam",abs(sig[0]-sig[-1]))
w=wave.open("cat_score.wav","wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
w.writeframes((sig*32767).astype(np.int16).tobytes()); w.close()

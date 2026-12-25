"""Clicks (sample jumps far above their surroundings) in every lesson stem; percussive share and hits of the genre mixes, bars 2-9."""
import sys,glob,json,numpy as np,soundfile as sf,librosa
W=sys.argv[1]
for f in sorted(glob.glob(W+'/*/*.wav')):
    y,r=sf.read(f);y=y.mean(1);d=np.abs(np.diff(y,2));w=441
    e=np.sqrt(np.convolve(d**2,np.ones(w)/w,'same'))+1e-5;k=np.where((d>14*e)&(d>.02))[0]
    if len(k):print('possible click',f[len(W):],[round(x/r,2) for x in k[:8]],len(k))
print('click scan done')
q=60/112
for s in('umka-genres-en','umka-genres'):
    Y={}
    for v in('rock','pop','bossa'):
        y,r=librosa.load(f'{W}/{s}/{v}.wav',sr=22050,offset=4*q,duration=32*q);h,p=librosa.effects.hpss(y,margin=(1,3))
        o=librosa.onset.onset_detect(y=p,sr=r);M=np.abs(librosa.stft(y))**2;F=librosa.fft_frequencies(sr=r)
        b=lambda a,c:10*np.log10(M[(F>=a)&(F<c)].sum()/M.sum())
        Y[v]=np.log1p(np.abs(librosa.stft(y))).ravel()
        print(s,v,f'percussive share {(p**2).sum()/(y**2).sum():.3f} hits/s {len(o)/len(y)*r:.2f} <150Hz {b(0,150):.1f} 150-500 {b(150,500):.1f} 2-5k {b(2000,5000):.1f} >5k {b(5000,11000):.1f}')
    print('  spectrogram correlation',{a+'-'+c:round(float(np.corrcoef(Y[a],Y[c])[0,1]),3) for a,c in(('rock','pop'),('rock','bossa'),('pop','bossa'))})

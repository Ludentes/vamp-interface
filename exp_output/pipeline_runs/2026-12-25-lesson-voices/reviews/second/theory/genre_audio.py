"""Genre takes in the focus bars: agreement with the 112 grid, lag between takes, share of melody notes whose pitch class is
among the strong ones at the written place, backbeat (snare band on beats 2/4 against 1/3), brightness, start level, joins."""
import json,sys,numpy as np,librosa
W=sys.argv[1];q=60/112
for s in('umka-genres-en','umka-genres'):
    d=json.load(open(f'playground/public/songs/{s}/song.json'));env={}
    for v in d['variants']:
        y,r=librosa.load(f"{W}/{s}/{v['id']}.wav",sr=22050)
        o=librosa.onset.onset_strength(y=y,sr=r,hop_length=256);env[v['id']]=o;t=np.arange(len(o))*256/r
        best=max(np.arange(108,116.01,.1),key=lambda b:abs(np.sum(o*np.exp(-2j*np.pi*t*b/60*2))))
        C=np.abs(librosa.cqt(y,sr=r,hop_length=256,fmin=librosa.note_to_hz('E4')/2**(.5/12)*2**(.5/12),n_bins=36,bins_per_octave=12))
        hit=[]
        for n in v['melody']:
            a,b=int((n['onset_q']+.25*n['dur_q'])*q*r/256),int((n['onset_q']+.85*n['dur_q'])*q*r/256)
            col=C[:,a:b].mean(1);k=n['pitch']-64
            hit.append(0<=k and col[k]>=np.sort(col[max(0,k-6):k+7])[-2])
        P=librosa.stft(y,n_fft=1024,hop_length=256);M=np.abs(P)**2;F=librosa.fft_frequencies(sr=r,n_fft=1024)
        def beat(lo,hi):
            e=np.log1p(1e3*M[(F>lo)&(F<hi)]).sum(0);z=np.maximum(0,np.diff(e,prepend=e[0]));a=[[],[],[],[]]
            for b in range(4,36):
                i=int(b*q*r/256);a[b%4].append(z[max(0,i-3):i+6].max())
            return [round(float(np.mean(x)/np.mean(sum(a,[]))),2) for x in a]
        c=librosa.feature.spectral_centroid(y=y,sr=r).mean();fl=librosa.feature.spectral_flatness(y=y).mean()
        rms=lambda a,b:20*np.log10(np.sqrt(np.mean(y[int(a*q*r):int(b*q*r)]**2))+1e-9)
        print(s,v['id'],f"tempo {best:.1f} melody pitch strong {sum(hit)}/{len(hit)} low-notes(<E4) {sum(n['pitch']<64 for n in v['melody'])} hits on beats 1-4: 1.5-5kHz {beat(1500,5000)} >6kHz {beat(6000,11000)} centroid {c:.0f} flat {fl:.4f} bar levels {[round(rms(4*b,4*b+4)) for b in range(17)]}")
    ks=list(env)
    for k in ks[1:]:
        a,b=env[ks[0]],env[k];n=min(len(a),len(b));a,b=a[:n]-a[:n].mean(),b[:n]-b[:n].mean();L=range(-40,41)
        c=[np.sum(a[40:n-40]*b[40+l:n-40+l]) for l in L];print('  lag',ks[0],k,f'{L[int(np.argmax(c))]*256/22050*1000:.0f} ms')

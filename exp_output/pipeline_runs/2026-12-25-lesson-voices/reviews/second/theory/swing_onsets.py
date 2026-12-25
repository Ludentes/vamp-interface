"""Cymbal offbeats from the band stems (drums flac of the build, high band >6 kHz) : onset place inside the beat, A vs B. Voice onset too."""
import sys,json,glob,numpy as np,librosa
W=sys.argv[1];q=60/132
for s in('umka-jazz-en','umka-jazz'):
    for vid in('original','straight'):
        files=[f for f in glob.glob(f'playground/pipeline/work/{s}/builds/{vid}/final/stems/*_drums.flac') if 'v2' not in f]+[f'{W}/{s}/{vid}_band.wav']
        for f in files:
            y,r=librosa.load(f,sr=44100,duration=8*4*q+.3)
            Y=np.abs(librosa.stft(y,n_fft=512,hop_length=64));fr=librosa.fft_frequencies(sr=r,n_fft=512)
            e=np.log1p(200*Y[fr>6000]).sum(0);on=np.maximum(0,np.diff(e,prepend=e[0]))
            pk=librosa.util.peak_pick(on,pre_max=30,post_max=30,pre_avg=100,post_avg=100,delta=on.max()*.12,wait=60)
            t=pk*64/r/q;ph=t%1
            for name,lo,hi in(('bars1-2',0,8),('bars1-8',0,32)):
                k=ph[(t>=lo)&(t<hi)];off=k[(k>.3)&(k<.85)];onb=np.where(k>.85,k-1,k);onb=onb[onb<.3]
                print(s,vid,f.split('/')[-1],name,'on-beat',len(onb),f'{np.median(onb):.3f}','offbeat',len(off),(f'{np.median(off):.3f} min {off.min():.3f} max {off.max():.3f}, gap from middle {1000*(np.median(off)-.5-np.median(onb))*q:.0f} ms' if len(off) else ''))

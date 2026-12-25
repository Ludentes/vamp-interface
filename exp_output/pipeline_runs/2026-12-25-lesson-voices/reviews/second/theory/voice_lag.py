"""When the voice reaches each new pitch, against the written beat (ms): on-beat and off-beat notes of bars 3-10, swing against straight."""
import json,sys,numpy as np,librosa
W=sys.argv[1];q=60/132
for s in('umka-jazz-en','umka-jazz'):
    for vid in('original','straight'):
        v=next(x for x in json.load(open(f'playground/public/songs/{s}/song.json'))['variants'] if x['id']==vid)
        y,r=librosa.load(f'{W}/{s}/{vid}_voice.wav',sr=22050,duration=41*q)
        f,_,_=librosa.pyin(y,fmin=180,fmax=900,sr=r,hop_length=64,frame_length=1024);T=np.arange(len(f))*64/r;m=69+12*np.log2(f/440)
        on=[];off=[];M=v['melody']
        for p,n in zip(M,M[1:]):
            if n['onset_q']>=40:break
            if p['pitch']==n['pitch'] or n['onset_q']-p['onset_q']-p['dur_q']>.1:continue
            mid=(p['pitch']+n['pitch'])/2;w=(T>n['onset_q']*q-.12)&(T<n['onset_q']*q+.25)&~np.isnan(m)
            up=np.where((m[w]>mid)==(n['pitch']>p['pitch']))[0]
            if not len(up):continue
            k=n['onset_q'];ph=(k+.2)%1-.2;(on if ph<.2 else off).append((T[w][up[0]]/q-np.floor(k+.2))*q*1000)
        print(s,vid,f'on-beat n={len(on)} median {np.median(on):.0f} ms after the beat; off-beat n={len(off)} median {np.median(off):.0f} ms after the beat ({np.median(off)/q/1000:.2f} of a beat)')

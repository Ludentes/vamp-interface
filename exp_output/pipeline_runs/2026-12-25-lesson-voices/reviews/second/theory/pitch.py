"""Sung pitch per note (pyin median over the middle 60% of the note) against song.json, per version, in given bars. Cents error."""
import json,sys,numpy as np,librosa
W,s,vids,a,b=sys.argv[1],sys.argv[2],sys.argv[3].split(','),int(sys.argv[4]),int(sys.argv[5])
N='C C# D D# E F F# G G# A A# B'.split()
d=json.load(open(f'playground/public/songs/{s}/song.json'));q=60/d['bpm']
for vid in vids:
    v=next(x for x in d['variants'] if x['id']==vid);f=v['stems']['voice']['file'][:-4]
    t0=(a-1)*4*q-.2;y,r=librosa.load(f'{W}/{s}/{f}.wav',sr=22050,offset=max(t0,0),duration=(b-a+1)*4*q+.8)
    f0,vo,p=librosa.pyin(y,fmin=180,fmax=900,sr=r,hop_length=128,frame_length=1024)
    T=np.arange(len(f0))*128/r+max(t0,0);out=[];bad=0
    for i,n in enumerate(v['melody']):
        if not (a-1)*4-.1<=n['onset_q']<b*4:continue
        on,du=n['onset_q']*q,n['dur_q']*q;m=(T>on+.25*du)&(T<on+.85*du)&~np.isnan(f0)
        if m.sum()<3:out.append(f"{i}:{n['syllable']}:--");continue
        mid=69+12*np.log2(np.median(f0[m])/440);e=100*(mid-n['pitch']);bad+=abs(e)>40
        out.append(f"{i}:{n['syllable']}:{N[n['pitch']%12]}{n['pitch']//12-1}{e:+.0f}")
    print(s,vid,'off>40c:',bad,'|',' '.join(out))

"""LUFS of band, voice and mix per version in the lesson's focus bars and whole song; voice/band similarity to A bar by bar."""
import json,sys,numpy as np,soundfile as sf,pyloudnorm as pl
W=sys.argv[1]
L={'phrase-ends':0,'major-minor':0,'blue-notes':0,'swing':0,'motif':0,'form':0,'words-tune':0,'genre':0}
def lufs(y,r):return pl.Meter(r).integrated_loudness(y)
for l in L:
    j=json.load(open(f'playground/public/lessons/{l}.json'))
    for lang in('en','ru'):
        s=j['song'][lang];d=json.load(open(f'playground/public/songs/{s}/song.json'));q=60/d['bpm']
        a,b=(j['focus_bars'][0]-1)*4*q,j['focus_bars'][1]*4*q
        ref=None
        for vid in j['variants']:
            v=next(x for x in d['variants'] if x['id']==vid)
            st={k:sf.read(f"{W}/{s}/{x['file'][:-4]}.wav",always_2d=True) for k,x in v['stems'].items()}
            r=44100;n=min(len(x[0]) for x in st.values());mix=sum(x[0][:n] for x in st.values())
            st={k:x[0][:n] for k,x in st.items()}|{'mix':mix}
            cut=lambda y:y[int(a*r):int(b*r)]
            row=' '.join(f"{k}:{lufs(cut(y),r):.1f}/{lufs(y,r):.1f}" for k,y in st.items())
            sim=''
            if ref:
                out={}
                for k in st:
                    if k=='mix' or k not in ref:continue
                    bars=[]
                    for bar in range(d['bars']):
                        i0,i1=int(bar*4*q*r),int((bar+1)*4*q*r)
                        x,y=ref[k][i0:i1].mean(1),st[k][i0:i1].mean(1);m=min(len(x),len(y));x,y=x[:m],y[:m]
                        e=np.sqrt(np.mean((x-y)**2)/(np.mean(x**2)+1e-10))
                        if e>.1:bars.append(bar+1)
                    out[k]=bars
                sim=f' differs-in-bars {out}'
            else: ref=st
            print(l,lang,vid,row,f'peak {np.abs(mix).max():.2f}',sim)

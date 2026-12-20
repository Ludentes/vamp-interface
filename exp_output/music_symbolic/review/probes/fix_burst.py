# fixes-v2-defaults.md probe: stop-burst position vs the next phoneme start in the six v2 dry vocals (justifies RELEASE_WINDOW_S).
import json, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt
B='/home/newub/w/vamp-interface/exp_output/music_symbolic/'
STOPS={"k","g","t","d","p","b","c","ch","ts","tS","jh"}
def base(n):
    b=n.split('/')[-1]
    if b in STOPS: return b
    if len(b)>1 and b[-1] in 'jy' and b[:-1] in STOPS: return b[:-1]
    return None
allo=[]
for d in ['ru_s5','en_s5','ru_S3','en_S2','ru_s5_awata','en_s5_awata']:
    ph=json.load(open(B+d+'/openutau/vocal.phonemes.json'))
    seq=sorted([p for n in ph['notes'] for p in n['phonemes']],key=lambda p:p['PositionMs'])
    x,sr=sf.read(B+f'{d}/final/stems/'+d.replace('_awata','')+'_vocal_dry.flac',always_2d=True); m=x.mean(1)
    h=sosfilt(butter(4,2000,'hp',fs=sr,output='sos'),m)
    env=np.abs(np.diff(h))
    offs=[]
    for i,p in enumerate(seq[:-1]):
        if not base(p['Phoneme']): continue
        r=seq[i+1]['PositionMs']/1000
        a=int((p['PositionMs']/1000)*sr); b=int((r+0.03)*sr)
        if b<=a: continue
        k=a+int(np.argmax(env[a:b]))
        offs.append(k/sr-r)
    o=np.array(offs)*1000; allo+=list(o)
    print(d,len(o),'median %.0f'%np.median(o),'p10 %.0f p90 %.0f'%tuple(np.percentile(o,[10,90])))
o=np.array(allo);print('all',len(o),'median %.0f p10 %.0f p25 %.0f p75 %.0f p90 %.0f'%(np.median(o),*np.percentile(o,[10,25,75,90])))

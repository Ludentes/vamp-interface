"""Do consonants and slides explain kappa 0.37? Perfect singer + silence in each note + scoop, together; and how many right notes are left. CPU."""
import json,sys,numpy as np
sys.path.insert(0,".")
from scripts.music_eval import pitch as P
j=json.load(open("exp_output/number_guide/rounding/jazz/takes/base_s6.json")); N=P.read_midi_notes(j["score_midi"]); n=6560
sc=P.score_contour(N,n,.01); hz=lambda m:440*2**((m-69)/12); rng=np.random.default_rng(0)
def run(name,sil,scoop,wrong):
    f=sc.copy(); bad=rng.random(len(N))<wrong
    for (a,b,_),w in zip(N,bad):
        k=int(a*100); e=int(b*100); f[k:e]+=2*w; s=k+int(round((b-a)*100*sil)); f[s:s+10]-=np.linspace(1.5,0,10)[:len(f[s:s+10])]*scoop; f[k:s]=np.nan
    r=P.melody(hz(f),N); print(name,{k:r[k] for k in ("dtw_kappa","dtw_acc_transp","dtw_chance_transp","voicing_recall","pitch_acc_50c")})
for a in (("18% silent",.18,0,0),("18% silent + scoop",.18,1,0),("18% silent, 11% notes wrong",.18,0,.11),("18% + scoop + 11% wrong",.18,1,.11),("scoop + 11% wrong, all voiced",0,1,.11)): run(*a)

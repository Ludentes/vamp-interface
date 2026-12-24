"""What costs kappa? A voice that sings every note exactly on pitch and on time, but is silent (unvoiced) for part of each note, as consonants and note ends are. Also: how far may the DTW shift, and what the real take gives."""
import json,sys,numpy as np
sys.path.insert(0,".")
from scripts.music_eval import pitch as P
j=json.load(open("exp_output/number_guide/rounding/jazz/takes/base_s6.json")); N=P.read_midi_notes(j["score_midi"]); n=6560
sc=P.score_contour(N,n,.01); hz=lambda m:440*2**((m-69)/12); print("notes",len(N),"score frames",int((~np.isnan(sc)).sum()),"song s",n*.01, "different pitches",len({p for *_,p in N}))
import librosa
r=round(.25*min(n//5,n//5)); print("DTW band radius: 0.25 of the shorter side =",r,"frames of 50 ms =",r*.05,"s")
show=lambda name,f:print(name,{k:P.melody(f,N)[k] for k in ("dtw_kappa","dtw_acc_transp","dtw_chance_transp","voicing_recall","pitch_acc_50c")})
show("perfect",hz(sc))
for q in (.1,.18,.25):
    f=sc.copy()
    for a,b,_ in N: k=int(a*100); f[k:k+int(round((b-a)*100*q))]=np.nan
    show(f"right pitch, first {q:.0%} of each note unvoiced",hz(f))
# scoops: the first 100 ms of each note starts 1.5 semitones low
f=sc.copy()
for a,b,_ in N: k=int(a*100); f[k:k+10]-=np.linspace(1.5,0,10)[:len(f[k:k+10])]
show("all voiced, 100 ms scoop of 1.5 st on every note",hz(f))
f=np.roll(sc,8); f[:8]=np.nan; show("everything 80 ms late",hz(f))
rng=np.random.default_rng(1); show("all voiced, frame noise sd 0.3 st",hz(sc+rng.normal(0,.3,n)))

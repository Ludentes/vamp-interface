"""Per-arm table: recall, Whisper, skipped, kappa, dropouts before the last sung note. Usage: table.py ARM..."""
import json,sys,statistics as st,itertools,mido,numpy as np,soundfile as sf
from pathlib import Path
R=Path(__file__).resolve().parents[1]; V={}
def drops(p,end):
    x,sr=sf.read(p,always_2d=True); x=x.mean(1); h=int(.05*sr); n=len(x)//h
    db=20*np.log10(np.sqrt((x[:n*h].reshape(n,h)**2).mean(1))+1e-9); low=db<np.percentile(db,85)-34; c=r=0
    for i in range(40,min(n,int(end/.05))):
        r=r+1 if low[i] else 0; c+=r==3
    return c
print("| arm | recall per seed | median | Whisper | skipped | kappa | dropouts per seed |\n|---|---|---|---|---|---|---|")
for a in sys.argv[1:]:
    D=[json.load(open(R/f"results/harness/{a}_s{s}.json"))["dims"] for s in range(1,9)]; T=[json.load(open(R/f"takes/{a}_s{s}.json")) for s in range(1,9)]
    end=mido.MidiFile(T[0]["score_midi"]).length; V[a]=[d["intelligibility"]["word_recall"] for d in D]
    print("|",a,"|"," ".join(f"{x:.2f}" for x in V[a]),"|",f"{st.median(V[a]):.3f}","|",f'{st.median(d["intelligibility"]["asr"]["whisper"]["word_recall"] for d in D):.3f}',"|"," ".join(str(d["completeness"]["skipped_lines"]) for d in D),"|",f'{st.median(d["melody"].get("dtw_kappa") or 0 for d in D):.3f}',"|"," ".join(str(drops(t["audio"],end)) for t in T),"|")
for a,b in itertools.combinations(sys.argv[1:],2):
    d=[y-x for x,y in zip(V[a],V[b])]; p=sum(abs(sum(s*x for s,x in zip(g,d)))>=abs(sum(d))-1e-12 for g in itertools.product((1,-1),repeat=8))/256
    print(f"\n{b} - {a}: median {st.median(d):+.3f}, better/worse {sum(x>0 for x in d)}/{sum(x<0 for x in d)}, sign-flip p {p:.3f}")

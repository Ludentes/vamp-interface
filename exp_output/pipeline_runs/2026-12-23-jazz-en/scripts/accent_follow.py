"""Do sung onsets sit on the displaced or the square rhythm? For each take, the separated vocal's onset strength is read at
the onsets that only the displaced score has, and at those that only the square score has (+-40 ms peak), over the mean
strength of the same take. Best constant lag within +-80 ms is removed first, on the onsets both scores share.
Usage: accent_follow.py DISPLACED.mid SQUARE.mid label=VOCAL ..."""
import sys,numpy as np,librosa,mido
def on(p):
    t=0;o=[]
    for m in mido.MidiFile(p):
        t+=m.time
        if m.type=="note_on" and m.velocity:o.append(t)
    return np.array(o)
A,B=on(sys.argv[1]),on(sys.argv[2]); near=lambda x,y:np.array([np.abs(y-t).min()<.06 for t in x])
oa,ob,sh=A[~near(A,B)],B[~near(B,A)],A[near(A,B)]; print("only displaced",len(oa),"only square",len(ob),"shared",len(sh))
for a in sys.argv[3:]:
    lab,p=a.split("=",1); y,sr=librosa.load(p,sr=22050); e=librosa.onset.onset_strength(y=y,sr=sr,hop_length=128); fps=sr/128; e=e/e.mean()
    f=lambda T,l:np.mean([e[max(0,int((t+l-.04)*fps)):int((t+l+.04)*fps)+1].max() for t in T])
    l=max(np.arange(-.08,.081,.01),key=lambda l:f(sh,l)); print(f"{lab}: lag {l*1000:+.0f} ms, shared {f(sh,l):.2f}, displaced-only {f(oa,l):.2f}, square-only {f(ob,l):.2f}")

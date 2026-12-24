"""Is the tune kept with the seven heads off? Note-level hits, f0 agreement take to take, and what a WRONG score gets. CPU."""
import json,sys,hashlib,statistics as st,numpy as np
sys.path.insert(0,'/home/newub/w/vamp-interface')
from scripts.music_eval import pitch as P
from scripts.music_eval.evaluate import SR
R='/home/newub/w/vamp-interface/exp_output/';H=R+'number_guide/heads_off/'
J=R+'pipeline_runs/2026-12-23-jazz/guides/jazz_ru_v6_chiA_d_acc-texture_full_score_sung.mid';N=P.read_midi_notes(J)
def f0(a,s):
    d=json.load(open(H+f'results/harness/{a}_s{s}.json'));z=np.load(R+f"music_eval/cache/sep/{d['sha256']}.npz")['vocal'];z=z if z.ndim==1 else z.mean(0 if z.shape[0]<9 else 1)
    f,_=P.f0_track(z,SR);return P.mask_to_segments(f,d['vocal_segments'])
def hits(f,notes,off):
    m=69+12*np.log2(f/440);h=[]
    for a,b,p in notes:
        x=m[max(0,int((a+off)/.01)):int((b+off)/.01)];x=x[~np.isnan(x)];h.append(len(x)>3 and abs(np.median(x)-p)<.5)
    return float(np.mean(h))
T=N[-1][1];beat=60/132
rng=np.random.default_rng(0)
def wrong(k):
    if k=='shuf': return [(a,b,int(q)) for (a,b,_),q in zip(N,rng.permutation([p for *_,p in N]))]
    ps=[p for *_,p in N];return [(a,b,ps[(i+k)%len(ps)]) for i,(a,b,_) in enumerate(N)]
F={}
for a in ('base','read7','randA'):
    for s in range(1,9): F[a,s]=f0(a,s)
    M=[P.melody(F[a,s],N) for s in range(1,9)]
    print(a,'kappa',[m['dtw_kappa'] for m in M],'note hits',[round(hits(F[a,s],N,m['global_offset_s']),3) for s,m in zip(range(1,9),M)],flush=True)
    for k in ('shuf',1,7,30): 
        W=wrong(k);print('   wrong notes',k,'note hits',round(st.mean(hits(F[a,s],W,-.05) for s in range(1,9)),3),'pitch acc',round(st.mean(P.melody(F[a,s],W,shuffles=1)['pitch_acc_50c'] for s in range(1,4)),3),flush=True)
def ag(x,y):
    n=min(len(x),len(y));x,y=x[:n],y[:n];b=~np.isnan(x)&~np.isnan(y);return float(np.mean(np.abs(12*np.log2(x[b]/y[b]))<.5))
print('f0 agreement (<50 cents) same seed base~read7',[round(ag(F['base',s],F['read7',s]),3) for s in range(1,9)],'base~randA',[round(ag(F['base',s],F['randA',s]),3) for s in range(1,9)]);print('other seeds base~base',round(st.mean(ag(F['base',s],F['base',t]) for s in range(1,9) for t in range(1,9) if s!=t),3),'read7~base',round(st.mean(ag(F['read7',s],F['base',t]) for s in range(1,9) for t in range(1,9) if s!=t),3))

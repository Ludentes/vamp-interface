"""What is in the band at 3-8 kHz; real gain incl. the 3x3 min and the voiced mask; radial gradient of the carve; pitch of the tones."""
import json, librosa, numpy as np, sys
from pathlib import Path
from scipy.ndimage import maximum_filter, uniform_filter
from scripts.music_symbolic import guide as G, drums as DR
R=Path("exp_output/pipeline_runs/2026-12-23-jazz"); B=R/"builds/jazz_ru_v6_chiA"; db=lambda x:20*np.log10(x+1e-12)
z=np.load("exp_output/number_guide/mix/mix.npz"); voice,band,car,V,Bd,Cr=(z[k] for k in("voice","band","car","V","B","C"))
score=json.loads((B/"logs/score.json").read_text()); notes=G.sung_notes(G.midi_notes(B/"midi/vocal_plain.mid"),score); t0=1.8181818; total=len(voice)
a,b=3.98,5.29; bt=60/132
print("hits in word",[(round(h["onset_q"]*bt-t0,3),h["kind"],h.get("vel")) for h in score["drums"] if a-.2<h["onset_q"]*bt-t0<b])
v=librosa.load(next((B/"final/stems").glob("*_vocal_dry.flac")),sr=G.SR,mono=True)[0][int(round(t0*G.SR)):][:total]; v=np.pad(v,(0,total-len(v)))
sc=.89/np.abs(v).max(); bp=lambda x,lo=3000,hi=8000:db(G.rms(G._band_pass(x,lo,hi)[int(a*G.SR):int(b*G.SR)]))
for kinds in [None]+sorted({h["kind"] for h in score["drums"]}):
    s=dict(score); 
    full=[(h["onset_q"],h["kind"],h["vel"]) for h in score["drums"]]
    d=DR.render(full,lambda q:q*bt,G.SR,total,t0=t0); a0,b0=int((notes[0][0]-t0)*G.SR),int((notes[-1][1]-t0)*G.SR); gain=G.rms(v[a0:b0])/G.rms(d[a0:b0])*10**(-6/20)*sc
    dd=DR.render([h for h in full if kinds is None or h[1]==kinds],lambda q:q*bt,G.SR,total,t0=t0)*gain
    if kinds is None: piano=band-dd; print("piano 3-8k",bp(piano),"band",bp(band),"voice",bp(voice))
    print("drum",kinds,"3-8k dB in word",round(bp(dd),1),"  1.5-4k",round(bp(dd,1500,4000),1))
print("drums vs voice RMS, sung region", db(G.rms((dd if False else (band-piano))[a0:b0]))-db(G.rms(voice[a0:b0])))
Mv=np.sqrt(maximum_filter(uniform_filter(V**2,size=(9,1)),size=(1,19))); f=librosa.fft_frequencies(sr=G.SR,n_fft=1024)[:,None]; lane=(f>=250)&(f<=8000)
fr=maximum_filter(np.sqrt((V**2).sum(0)),size=19); vo=np.broadcast_to(fr>np.percentile(fr,99)*10**(-2),Mv.shape)
g0=np.where(vo&lane,np.minimum(1,Mv*10**-.5/(Bd+1e-12)),1.); g=np.minimum(g0,uniform_filter(g0,size=(3,3)))
F=lambda t:int(round(t*G.SR/256)); W=slice(F(a),F(b)); L=lane[:,0]
for n,x in (("formula",g0),("with 3x3 step",g)): print(n,"share of lane cells cut (any)",(x[L][:,W]<1).mean(),"cut >1 dB",(x[L][:,W]<10**-.05).mean(),"3-8k only",(x[(f[:,0]>=3000)&(f[:,0]<=8000)][:,W]<1).mean(), "energy kept in lane dB",10*np.log10(((x*Bd)[L][:,W]**2).sum()/(Bd[L][:,W]**2).sum()))
k,t=int(round(5390.625/46.875)),F(4.3733333); print("cell: g0",g0[k,t],"g",g[k,t],"dB",db(g0[k,t]),db(g[k,t]),"after/allowed",Cr[k,t],Mv[k,t]*10**-.5)
print("4.32s cells: g0,g", [(hz,round(float(g0[int(round(hz/46.875)),F(4.32)]),3),round(float(g[int(round(hz/46.875)),F(4.32)]),3)) for hz in (422,1500,3000,5016,6516)], "raw voice 422", V[9,F(4.32)])
# gradient: scale the band by (1+e): does the carved band get louder in cut cells?
c2=G.carve(voice,band*1.1); S=np.abs(librosa.stft(c2,n_fft=1024,hop_length=256)); C1=np.abs(librosa.stft(G.carve(voice,band),n_fft=1024,hop_length=256)); cut=(g<.3)&vo&lane
print("band x1.1 -> carved cells with gain<0.3 change x", (S[cut].sum()/C1[cut].sum()))
c3=G.carve(voice*1.1,band); S=np.abs(librosa.stft(c3,n_fft=1024,hop_length=256)); print("voice x1.1 -> x",(S[cut].sum()/C1[cut].sum()))
c4=G.carve(voice,band*1.1);print("max diff file", np.abs(z["mix"]-__import__("soundfile").read(json.loads((R/"guides/jazz_ru_v6_chiA_d_acc-texture.json").read_text())["audio"])[0][:,0]).max())

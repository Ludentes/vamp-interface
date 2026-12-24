"""From the saved VAE trace: energy interval of one frame's reach, SNR per channel/best gain, spectrum error, std, receptive field, latents."""
import torch, numpy as np
V=torch.load("exp_output/number_guide/chiA_s6/vae.pt",weights_only=False); print({k:(tuple(v.shape) if hasattr(v,'shape') else type(v).__name__) for k,v in V.items()})
d=V["frame108_effect"].double(); e=d**2; c=torch.cumsum(e,0)/e.sum(); q=lambda p:float(torch.searchsorted(c,torch.tensor(p).double()))/48000
print("energy 5-95%",q(.05),q(.95),"amp-cum 5-95",[float(torch.searchsorted(torch.cumsum(d,0)/d.sum(),torch.tensor(p).double()))/48000 for p in(.05,.95)],"energy inside frame",float(e[207360:209280].sum()/e.sum()), "peak",float(d.argmax())/48000)
for th in(1e-2,1e-3,1e-4,1e-5,0): w=torch.nonzero(d>th*d.max()).flatten(); print("thr",th,float(w.min())/48000,float(w.max())/48000)
g=V["guide_audio"][:,:V["rec_guide"].shape[-1]].double(); r=V["rec_guide"].double(); s=lambda a,b:float(10*torch.log10(a.pow(2).mean()/(a-b).pow(2).mean())); print("SNR",s(g,r),"rec L-R diff",float((r[0]-r[1]).pow(2).mean().sqrt()),"rms",float(g.pow(2).mean().sqrt()))
k=(g*r).sum()/(r*r).sum(); print("best gain",float(k),s(g,k*r),"corr",float(torch.corrcoef(torch.stack([g.flatten(),r.flatten()]))[0,1]))
w=torch.hann_window(2048).double(); S=lambda x:torch.stft(x[0],2048,512,window=w,return_complex=True); G,Rr=S(g),S(r)
for lo,hi in((0,300),(300,1000),(1000,4000),(4000,8000),(8000,16000)):
    f=torch.arange(1025)*48000/2048; m=(f>=lo)&(f<hi); a,b=G[m],Rr[m]; coh=float((a*b.conj()).sum().abs()/(a.abs().pow(2).sum()*b.abs().pow(2).sum()).sqrt()); print(lo,hi,"band SNR",round(float(10*torch.log10(a.abs().pow(2).sum()/(a-b).abs().pow(2).sum())),1),"coherence",round(coh,3),"energy share",round(float(a.abs().pow(2).sum()/G.abs().pow(2).sum()),3))
for fl in(-20,-40,-60,-200): M=20*torch.log10(G.abs()/G.abs().max()+1e-12)>fl; x=(20*torch.log10((G.abs()+1e-9)/(Rr.abs()+1e-9))).abs()[M]; print("cells within",fl,"dB of max: median |dB|",round(float(x.median()),2),"mean",round(float(x.mean()),2),"share",round(float(M.double().mean()),2))
print("std median",float(V["std"].median()),"max",float(V["std"].max()),"mean std",float(V["mean"].std()),"channel means abs max",float(V["mean"].mean(1).abs().max()), "final?")
print("enc",V["enc_shapes"]); print("dec",V["dec_shapes"]); print("noise rms",V["noise_song_rms"],V["process_out"])

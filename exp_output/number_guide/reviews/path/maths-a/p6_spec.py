"""How much does 'a typical cell differs by 3.4 dB' depend on which cells count? Tries usual STFT settings and level floors."""
import torch
V=torch.load("exp_output/number_guide/chiA_s6/vae.pt",weights_only=False); g=V["guide_audio"][:,:3148800].mean(0); r=V["rec_guide"].mean(0)
for n,h in((1024,256),(2048,512),(4096,1024)):
    w=torch.hann_window(n); G,R=(torch.stft(x,n,h,window=w,return_complex=True).abs() for x in(g,r)); d=(20*torch.log10((G+1e-5)/(R+1e-5))).abs(); f=torch.arange(n//2+1)*48000/n
    print(n,{fl:round(float(d[G>G.max()*10**(fl/20)].median()),2) for fl in(-30,-40,-50,-60,-80)},"all",round(float(d.median()),2),"per lane, cells above -60 dB:",{(a,b):round(float(d[(f>=a)&(f<b)][G[(f>=a)&(f<b)]>G.max()*1e-3].median()),1) for a,b in((0,1000),(1000,4000),(4000,8000),(8000,16000))})

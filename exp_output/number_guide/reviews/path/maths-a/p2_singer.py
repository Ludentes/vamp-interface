"""Scoop size/time, vocoder determinism + sensitivity to pitch, clocks, vibrato in cover clock."""
import json, numpy as np, onnxruntime as ort
Z=np.load("exp_output/number_guide/singer/singer.npz"); J=json.load(open("exp_output/number_guide/singer/singer.json"))
FR=512/44100; t=Z["t0"]/1000-1.8181818+np.arange(len(Z["midi"]))*FR
print("mid frame t",t[J["mid_frame"]], "vowel", 5.92897-1.81818, 5.92897+.46875-1.81818)
for i in range(190,275): print(f"{t[i]:.3f} base {Z['base'][i]:.2f} pitd {Z['pitd'][i]:+.3f} vib {Z['vib'][i]:+.3f}", end=" | " if i%3 else "\n")
print()
S="/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers/Chiaki/dsvocoder/chiaki_vocoder_2026.12.1.onnx"; v=ort.InferenceSession(S,providers=["CPUExecutionProvider"])
f0=(440*2**((Z["midi"]-69)/12)).astype(np.float32)[None]; m=Z["mel"][None]
r=lambda f:v.run(None,{"mel":m,"f0":f.astype(np.float32)})[0].reshape(-1); a,b=r(f0),r(f0); c=lambda x,y:np.corrcoef(x,y)[0,1]
print("same input twice",np.abs(a-b).max(),c(a,b),"cached",c(a,Z["wav"]),"f0+1cent",c(a,r(f0*2**(1/1200))),"f0+5c",c(a,r(f0*2**(5/1200))))
w=Z["wav"]; print("per-frame corr with cached by second:",[round(c(a[k:k+22050],w[k:k+22050]),3) for k in range(0,len(w)-22050,22050)])
print("mel range",m.min(),m.max(), "sh stripes frames")

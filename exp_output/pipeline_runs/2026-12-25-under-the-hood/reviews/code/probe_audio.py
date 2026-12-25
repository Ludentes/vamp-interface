# Is the start page's recording the take the word times come from? Correlate waveforms.
import subprocess, numpy as np, json
from pathlib import Path
R=Path('.'); 
def load(p,sr=8000):
    return np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",str(p),"-ac","1","-ar",str(sr),"-f","f32le","-"],capture_output=True,check=True).stdout,np.float32)
rec=load("playground/public/songs/umka-jazz/steps/recording.m4a")
cands={"base_s6":"exp_output/number_guide/heads_off/audio/base_s6.flac","words_A":"playground/public/hood/words_A.m4a"}
chk=json.load(open("exp_output/number_guide/chiA_s6/check.json"))
take=json.load(open(chk["take"])); 
a=take.get("audio") or str(Path(chk["take"]).with_suffix(".flac"))
cands["chiA_s6"]=a
for n,p in cands.items():
    if not Path(p).exists(): print(n,"missing",p); continue
    x=load(p); m=min(len(x),len(rec),16*8000); 
    f=np.fft.irfft(np.fft.rfft(rec[:m],2*m)*np.conj(np.fft.rfft(x[:m],2*m)))
    k=int(np.argmax(np.abs(f))); lag=(k if k<m else k-2*m)/8000
    print(n,p,len(x)/8000,len(rec)/8000,"peak corr",round(float(np.abs(f).max()/np.linalg.norm(rec[:m])/np.linalg.norm(x[:m])),3),"lag",lag)

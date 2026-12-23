"""Where do the shipped voices of `original` and `open-end` differ? Usage: python shipped_voice_diff.py SONG_DIR"""
import subprocess, sys
import numpy as np
def dec(p): return np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",p,"-f","f32le","-ac","1","-ar","22050","-"],capture_output=True,check=True).stdout,np.float32)
a, b = (dec(f"{sys.argv[1]}/{n}_voice.m4a") for n in ("original","open-end")); n=min(len(a),len(b)); a,b=a[:n],b[:n]; w=2205
ref=np.sqrt(np.mean(a**2)); rel=np.array([20*np.log10(np.sqrt(np.mean((a[i:i+w]-b[i:i+w])**2))/ref+1e-9) for i in range(0,n-w,w)])
runs=[]; 
for i,x in enumerate(rel):
    if x>-25:
        if runs and i-runs[-1][1]<=5: runs[-1][1]=i
        else: runs.append([i,i])
print(sys.argv[1],"differ (over -25 dB):",[(round(s/10,1),round(e/10+.1,1)) for s,e in runs],"elsewhere max dB:",round(max(x for i,x in enumerate(rel) if not any(s-1<=i<=e+1 for s,e in runs)),1))

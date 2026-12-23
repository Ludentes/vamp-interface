"""Which build stem does each shipped file hold? Prints the best-matching source per shipped stem."""
import glob, subprocess, numpy as np, sys
dec=lambda p: np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",p,"-f","f32le","-ac","1","-ar","16000","-"],capture_output=True,check=True).stdout,np.float32)
for s in ("umka-jazz","umka-jazz-en"):
    src={p:dec(p) for p in glob.glob(f"playground/pipeline/work/{s}/builds/*/final/stems/*.flac") if "_dry" not in p}
    for f in sorted(glob.glob(f"playground/public/songs/{s}/*.m4a")):
        y=dec(f); best=[]
        for p,x in src.items():
            n=min(len(x),len(y),16000*60); a,b=x[:n],y[:n]; best.append((float(np.corrcoef(a,b)[0,1]),p.split("builds/")[1]))
        print(f.split("songs/")[1],[(round(c,4),p) for c,p in sorted(best)[::-1][:2]])

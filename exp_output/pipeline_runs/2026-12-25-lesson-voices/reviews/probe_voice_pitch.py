"""Exported voice stems against their written melody: pitch at the middle of each long enough note (autocorrelation). Repo root."""
import json, subprocess, sys
import numpy as np
P = "playground/public/songs/"
def dec(p):
    return np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",p,"-f","f32le","-ac","1","-ar","16000","-"],capture_output=True,check=True).stdout, np.float32)
def f0(y):
    y = y - y.mean(); a = np.correlate(y, y, "full")[len(y)-1:]
    lo, hi = 16000//1100, 16000//180; k = lo + int(np.argmax(a[lo:hi])); return 16000/k
for s in sys.argv[1:]:
    d = json.load(open(P+s+"/song.json"))
    for v in d["variants"]:
        if "voice" not in v["stems"]: continue
        y = dec(P+s+"/"+v["stems"]["voice"]["file"]); q = 60/d["bpm"]; e = []
        for n in v["melody"]:
            if n["dur_q"]*q < 0.2: continue
            c = int((n["onset_q"]+n["dur_q"]*0.6)*q*16000); e.append(69+12*np.log2(f0(y[c-500:c+500])/440)-n["pitch"])
        e = np.array(e); f = (e+6)%12-6
        print(s, v["id"], "notes", len(e), "within 0.6 semitone (octave folded)", round(float(np.mean(np.abs(f)<0.6)),2), "median", round(float(np.median(f)),2))

import numpy as np
from scripts.music_eval import spectral as S
from scripts.music_eval.audio import vocal_segments, frame_db
SR=44100
def tone(f0, dur, harm=8):
    t = np.arange(int(dur * SR)) / SR
    y = sum(np.sin(2*np.pi*f0*k*t)/k for k in range(1, harm+1))
    return (0.2*y/np.max(np.abs(y))).astype(np.float32)
def phrases(tail_s):
    out=[]
    for _ in range(4):
        ph = tone(220,1.0)
        if tail_s:
            t=np.arange(int(tail_s*SR))/SR
            ph=np.concatenate([ph, tone(220,tail_s)[:len(t)]*np.exp(-t/(tail_s/6.9))])
        out += [ph, np.zeros(int(1.5*SR), np.float32)]
    return np.concatenate(out)
print("frames per 200s at hop .005:", len(frame_db(np.zeros(200*SR,np.float32), SR, win_s=0.02, hop_s=0.005)), "nominal", 200/0.005)
for tail in (0, 0.3, 1.0):
    y = phrases(tail)
    for lead in (0, 60, 120, 170):
        z = np.concatenate([np.zeros(lead*SR, np.float32), y])
        r = S.room(z, vocal_segments(z, SR), SR)
        print(tail, lead, r)

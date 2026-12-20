import sys, time, numpy as np
sys.path.insert(0, "/home/newub/w/vamp-interface")
from scripts.music_eval.spectral import clicks
sr = 44100; rng = np.random.default_rng(1)
def music(n):
    t = np.arange(n)/sr
    s = 0.2*np.sin(2*np.pi*220*t)+0.1*np.sin(2*np.pi*331*t)+0.01*rng.standard_normal(n)
    return s
n = 2048*40
base = music(n)
def test(pos, ch=0, stereo=False):
    x = np.stack([base, base], 1).astype(np.float32).copy() if stereo else base[:,None].astype(np.float32).copy()
    if stereo: x[pos,:] += 0.5
    else: x[pos,0] += 0.5
    return clicks(x, sr)
print("clean:", clicks(np.stack([base,base],1).astype(np.float32), sr))
for pos in [2048*5+100, 2048*5+10, 2048*5+23, 2048*5+24, 2048*5, 2048*5+2047, 2048*39+100, 2048*39+10]:
    print("pos in block", pos%2048, "blk", pos//2048, "->", test(pos))
print("stereo same click:", test(2048*5+100, stereo=True))
# exact multiple length: last full block skipped
print("n=40 blocks exact; click in block 39 (last) at +100:", test(2048*39+100), " (expect hit)")
# partial tail
x = np.concatenate([base, music(1500)]); x = x[:,None].astype(np.float32); x[n+700,0]+=0.5
print("click in partial tail:", clicks(x, sr))
# silence / quiet
q = (base*0.004)[:,None].astype(np.float32); q[2048*5+100,0]+=0.5; print("quiet-bed click:", clicks(q, sr))
z = np.zeros((n,1),np.float32); z[2048*5+100,0]=0.5; print("silence+click:", clicks(z, sr))
# 3 minute stereo runtime
big = np.stack([music(sr*180), music(sr*180)],1).astype(np.float32)
t=time.time(); r=clicks(big, sr); print("3min stereo runtime %.1fs"%(time.time()-t), "hits", len(r))

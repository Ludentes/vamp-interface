import sys, numpy as np
sys.path.insert(0, "/home/newub/w/vamp-interface")
from scripts.music_eval.spectral import structure
from scripts.music_eval import gates
sr=22050; rng=np.random.default_rng(0)
def tone(s): return 0.1*rng.standard_normal(int(s*sr))
def z(s): return np.zeros(int(s*sr))
segs=[(1.0,2.0)]
def r(name,x):
    o=structure(segs,x,sr); print(name,{k:o[k] for k in ("duration_s","longest_dead_air_s","leading_silence_s","trailing_silence_s")})
r("lead3 tone5 gap4 tone5 trail6", np.concatenate([z(3),tone(5),z(4),tone(5),z(6)]))
r("no silence", tone(10))
r("all silent 10s", z(10))
r("tone only 1 frame", np.concatenate([z(5),tone(0.1),z(5)]))
r("short 0.05s", z(0.05))
res={"lang":"en","dims":{"structure":structure(segs,z(10),sr)|{}}}
print(gates.check(res))

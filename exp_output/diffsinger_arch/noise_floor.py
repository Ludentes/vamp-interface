"""Run-to-run noise floor of the vowel-envelope features: same inputs, second render (sampler noise only).
Usage: python -I noise_floor.py"""
import sys, numpy as np
sys.argv = ["x", "listen_wav"]
import importlib.util
spec = importlib.util.spec_from_file_location("tp", "travel_probe.py")
src = open("travel_probe.py").read().split("def travel(")[0]
ns = {}; exec(src, ns)
import pathlib
a = ns["vowel_feats"]("c01"); b = ns["vowel_feats"]("t02")
ns["d"] = pathlib.Path("listen_wav_rerun")
a2 = ns["vowel_feats"]("c01"); b2 = ns["vowel_feats"]("t02")
print("rerun distance c01 per vowel:", np.round(np.linalg.norm(a2 - a, axis=1), 2).tolist())
print("rerun distance t02 per vowel:", np.round(np.linalg.norm(b2 - b, axis=1), 2).tolist())
print("rerun c01 projection on orig->vivid:", np.round([np.dot(a2[k]-a[k], b[k]-a[k])/np.dot(b[k]-a[k], b[k]-a[k]) for k in range(6)], 2).tolist())

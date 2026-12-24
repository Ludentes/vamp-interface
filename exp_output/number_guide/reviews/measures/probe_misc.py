"""Old kappa unchanged on the same pitch line? Few readable notes. Calibration job list. """
import sys, subprocess, types, json; sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from scripts.music_eval import pitch as P
old = types.ModuleType("old"); exec(subprocess.check_output(["git", "show", "HEAD:scripts/music_eval/pitch.py"], text=True), old.__dict__)
sys.path.insert(0, "tests/music_eval")
from test_v15_measures import NOTES, sing
rg = np.random.default_rng(3); f = sing(NOTES, .18, 1.5) * 2 ** (rg.normal(0, .3, 2000) / 12)
a, b = old.melody(f, NOTES), P.melody(f, NOTES); print("old keys identical:", all(a[k] == b[k] for k in a), "new:", {k: b[k] for k in b if k not in a})
for n in (3, 5, 8): print("only", n, "of 36 notes sung:", {k: v for k, v in P.melody(sing(NOTES[:n]), NOTES).items() if "notes" in k or k in ("dtw_kappa", "voicing_recall")})
import importlib.util as u; sp = u.spec_from_file_location("cal", "scripts/number_guide/calibrate_notes.py"); c = u.module_from_spec(sp); sp.loader.exec_module(c)
import collections; J = c.jobs(); print(collections.Counter(j[0] for j in J)); print("accepted", [(j[1], j[3].split("/")[-1]) for j in J if j[0] == "accepted"])
print("blues group scored against:", {("jz" if "blues" in j[3] else "bl") for j in J if j[0].startswith("blues") or j[1].startswith("b3")}, "others:", {("jz" if "blues" in j[3] else "bl") for j in J if not (j[0].startswith("blues") or j[1].startswith("b3"))})
r = np.random.default_rng(0)
for base in (1.0, .93, .85): 
    for sh in (.1, .2, .3): x = [np.mean((r.random(122) < base) & (r.random(122) >= sh)) for _ in range(5000)]; print(f"arithmetic: right {base}, damaged {sh}: median {np.median(x):.2f}, share below 0.75: {np.mean(np.array(x) < .75):.2f}")

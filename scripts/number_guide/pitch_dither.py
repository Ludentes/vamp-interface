"""Does the melody score of one file change from run to run?  Five measurements per file as the harness does it, five with a fixed seed.  bash scripts/music_eval/uvrun.sh python scripts/number_guide/pitch_dither.py OUT.json"""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from scripts.music_eval import pitch as P, audio as A
R = {}
for song, s in (("jazz", 6), ("blues", 4), ("en", 1)):
    h = json.load(open(f"exp_output/number_guide/rounding/{song}/results/harness/base_s{s}.json")); v = np.load(A.cache_dir() / "sep" / f"{h['sha256']}.npz")["vocal"]; N = P.read_midi_notes(json.load(open(f"exp_output/number_guide/rounding/{song}/takes/base_s{s}.json"))["score_midi"]); R[song] = {}
    for mode in ("free", "seeded"):
        o = []
        for i in range(5):
            if mode == "seeded": np.random.seed(0)
            m = P.melody(P.mask_to_segments(P.f0_track(v, A.SR)[0], h["vocal_segments"]), N); o.append([round(m[k], 3) for k in ("dtw_kappa", "pitch_acc_50c", "onset_f1_100ms")])
        R[song][mode] = o
json.dump(R, open(sys.argv[1], "w"), indent=1); print(json.dumps(R))

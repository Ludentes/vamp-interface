"""Tune measure on the pitch lines calibrate_notes.py has already cached (read only, CPU, one process).
 A: calibration's shuffled/damaged test keeps the shift and key found with the RIGHT score; here they are found again with the wrong score, as the bench would.
 B: notes_right of the right score, readable share, key found."""
import sys, json, hashlib; sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from scripts.music_eval import pitch as P
def fast(f, N):
    P_dtw = P._dtw_acc; P._dtw_acc = lambda *a: (0., 0.)
    try: return P.melody(f, N)
    finally: P._dtw_acc = P_dtw
C = Path("exp_output/music_eval/cache/f0_v15"); E = Path("exp_output"); T = .75; out = []
js = [("en", p) for p in sorted((E/"number_guide/rounding/en/results/harness").glob("base_s[5-8].json"))]
js += [("K0" if "_ns" not in p.stem else "K" + p.stem.split("_ns")[1][0], p) for p in sorted((E/"ace_ru_cover/results/harness").glob("v3b_ru_c1f_full_ru_acute_capA_dry_cs1.00_*s*.json"))]
print("file, right, readable, key, off | shuffled max: fixed, re-found | damaged 30% (10 draws): fails fixed, fails re-found")
for g, p in js:
    d = json.loads(p.read_text())
    if not d["score"] or not Path(d["file"]).exists(): print("MISSING", p.stem); continue
    c = C / f"{hashlib.sha256(Path(d['file']).read_bytes()).hexdigest()[:16]}.npy"
    if not c.exists(): continue
    f = np.load(c); N = P.read_midi_notes(d["score"]); m = fast(f, N); vm = 69 + 12*np.log2(f/440); r = np.random.default_rng(1); ps = [q for *_, q in N]
    fx, re_, a1, a2 = [], [], 0, 0
    for _ in range(10):
        S = [(a, b, int(q)) for (a, b, _), q in zip(N, r.permutation(ps))]; fx.append(P.note_hits(vm, S, m["global_offset_s"], m["transpose_st"])[0]); re_.append(fast(f, S)["notes_right"])
        D = [(a, b, q + (int(r.choice([-3,-2,-1,1,2,3])) if r.random() < .3 else 0)) for a, b, q in N]; a1 += P.note_hits(vm, D, m["global_offset_s"], m["transpose_st"])[0] < T; a2 += fast(f, D)["notes_right"] < T
    print(f"{g:6}{p.stem[-14:]:15} {m['notes_right']:.3f} {m['notes_readable']:.3f} {m['transpose_st']:+d} {m['global_offset_s']:+.2f} | {max(fx):.3f} {max(re_):.3f} | {a1}/10 {a2}/10", flush=True)

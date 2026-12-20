# Shows: stress_fit breaks metric-weight ties by duration (tuple compare) while the design says ties count half; compares both on every draft.
import sys, glob; sys.path.insert(0, ".")
from scripts.music_spec.spec import load_draft
from scripts.music_spec.score_spec import score, _words
def design_stress_fit(s):
    fit = n = 0
    for w in _words(s):
        if len(w) < 2: continue
        n += 1
        ws = [s.metric_weight(f.onset) for _, f, _ in w]
        si = next(i for i, (syl, _, _) in enumerate(w) if syl.stressed)
        o = [x for i, x in enumerate(ws) if i != si]
        fit += 1 if all(ws[si] > x for x in o) else 0.5 if all(ws[si] >= x for x in o) else 0
    return fit / n if n else 1.0
for p in sorted(glob.glob("data/song_spec/drafts/*/*.abc")) + ["data/song_spec/reference/silent_night.abc"]:
    s = load_draft(p); r = score(s)
    if not r["pass"]: continue
    a, b = r["scores"]["text"]["stress_fit"], design_stress_fit(s)
    print(f"{p.split('/')[-2]+'/'+p.split('/')[-1]:22s} code {a:.3f} design {b:.3f}" + ("  <-- differs" if abs(a - b) > 1e-6 else ""))

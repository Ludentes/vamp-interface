"""Two programs, two roundings, ten cells. Median over seeds, then over songs (the four genre-scan cells are one song, so are the two Korobeiniki)."""
import json, statistics as st
from pathlib import Path
from scipy.stats import wilcoxon
R = Path(__file__).resolve().parents[1]; P = R.parent; D = P / "2026-12-25-demon-many-songs/results/harness"
RUN = {**dict.fromkeys(["korob_rock", "korob_pop", "ode_pop", "auld_rock"], "2026-12-25-known-tunes"), "en_v3b": "2026-12-24-rewrite",
       **dict.fromkeys(["h_funk", "h_disco", "h_reggae", "h_bossa"], "2026-12-25-genre-scan"), "v1": "2026-12-25-jingle"}
SONG = lambda c: c.split("_")[0]
ARMS = {"ours, ComfyUI rounding": lambda c, s: P / RUN[c] / f"results/harness/{c}_s{s}.json", "ours, authors' rounding": lambda c, s: R / f"results/harness/ours_clip_{c}_s{s}.json",
        "DEMON, ComfyUI rounding": lambda c, s: R / f"results/harness/dm_tanh_{c}_s{s}.json", "DEMON, authors' rounding": lambda c, s: D / f"dm_match_{c}_s{s}.json"}
MS = {"notes right": ("melody", "notes_right"), "note starts": ("melody", "onset_f1_100ms"), "words": ("intelligibility", "word_recall"), "buzz, dB": ("timbre", "hf_hnr_db")}
def val(f, m):
    if not f.exists(): return None
    return json.loads(f.read_text())["dims"][m[0]].get(m[1])
V = {n: {a: {(c, s): val(f(c, s), m) for c in RUN for s in range(1, 9)} for a, f in ARMS.items()} for n, m in MS.items()}
def songs(a, b=None):
    out = {}
    for c in RUN:
        for s in range(1, 9):
            x = a[c, s]; y = b[c, s] if b else 0
            if x is not None and y is not None: out.setdefault(SONG(c), []).append(x - y)
    return {k: st.median(v) for k, v in out.items()}
N = list(ARMS); print("takes scored:", {a: sum(v is not None for v in V["notes right"][a].values()) for a in N})
print("\n| Measure | " + " | ".join(N) + " |\n|---|---|---|---|---|")
for n in MS: print(f"| {n} | " + " | ".join(f"{st.median(songs(V[n][a]).values()):.3f}" for a in N) + " |")
print("\n| Measure | Change | Median over songs | Songs up / down | Chance |\n|---|---|---|---|---|")
for n in MS:
    for label, a, b in (("ours: authors' instead of ComfyUI's", N[1], N[0]), ("DEMON: authors' instead of ComfyUI's", N[3], N[2]), ("DEMON against ours, both authors'", N[3], N[1]), ("DEMON against ours, both ComfyUI's", N[2], N[0])):
        d = list(songs(V[n][a], V[n][b]).values())
        p = wilcoxon(d).pvalue if any(d) else 1
        print(f"| {n} | {label} | {st.median(d):+.3f} | {sum(x > 0 for x in d)} / {sum(x < 0 for x in d)} | {p:.3f} |")
print("\n| Notes right by cell | " + " | ".join(N) + " |\n|---|---|---|---|---|")
for c in RUN: print(f"| {c} | " + " | ".join(f"{st.median([v for (k, _), v in V['notes right'][a].items() if k == c and v is not None] or [float('nan')]):.3f}" for a in N) + " |")

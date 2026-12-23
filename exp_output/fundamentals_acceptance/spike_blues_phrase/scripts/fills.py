"""Fill check. Per line: sung window = first note on .. last note off (score.json of the arm's build, minus shift_s);
fill window = last note off + 0.3 s .. next line's first note - 0.2 s (line 9: to the end of its 4-bar slot).
For each cover (and the guide): level of the separated vocal and of the mix in fill vs sung windows (dB, pooled energy),
share of fill 50 ms frames where the vocal is within 20 dB of its sung level, and the words GigaAM / Whisper read in each
fill window of the separated vocal (words only counted as audible when the window's vocal is within 25 dB of sung).
Usage (repo root): bash scripts/music_eval/uvrun.sh python -I fills.py   -> results/fills.json, results/fills.md"""
import json, sys, statistics as st
from pathlib import Path
import numpy as np, librosa
sys.path.insert(0, "/home/newub/w/vamp-interface")
from scripts.music_eval import asr
F = Path("/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance"); S = F / "spike_blues_phrase"; T = F / "spike_blues_tempo"
ARMS = {"p60": (S, "blues_p60"), "p76": (S, "blues_p76"), "p90": (S, "blues_p90"), "t90l": (T, "blues_t90")}
SR = 16000

def windows(base, name):
    g = json.load(open(base / f"guides/{name}_tr1_pexp60fixvib_acc-none.json")); beat = 60 / g["bpm"]; shift = g["shift_s"]
    sc = json.load(open(base / f"builds/{name}_tr1_pexp60fixvib/logs/score.json"))
    L = {}
    for n in sc["vocal"]:
        if n["kind"] == "breath": continue
        a, b = n["onset_q"] * beat - shift, (n["onset_q"] + n["dur_q"]) * beat - shift
        x = L.setdefault(n["line"], [a, b]); x[0] = min(x[0], a); x[1] = max(x[1], b)
    sung = [L[k] for k in sorted(L)]
    fill = [(sung[i][1] + 0.3, (sung[i + 1][0] if i + 1 < len(sung) else sung[i][0] + 16 * beat) - 0.2) for i in range(len(sung))]
    return sung, fill

def cut(y, w): return y[int(max(w[0], 0) * SR):int(max(w[1], 0) * SR)]
def db(x): return float(10 * np.log10(np.mean(x ** 2) + 1e-12))
def pooled(y, ws): return db(np.concatenate([cut(y, w) for w in ws]))

def analyse(voc_path, mix_path, sung, fill, words=True):
    v = librosa.load(voc_path, sr=SR, mono=True)[0]; m = librosa.load(mix_path, sr=SR, mono=True)[0]
    vs, vf, ms, mf = pooled(v, sung), pooled(v, fill), pooled(m, sung), pooled(m, fill)
    h = SR // 20; fr = []
    for w in fill:
        c = cut(v, w); fr += [db(c[i:i + h]) for i in range(0, len(c) - h + 1, h)]
    out = {"voc_fill_minus_sung_db": vf - vs, "mix_fill_minus_sung_db": mf - ms, "voc_active_share": float(np.mean([f > vs - 20 for f in fr])),
           "fill_s": sum(b - a for a, b in fill), "lines": []}
    for i, w in enumerate(fill):
        c = cut(v, w).astype(np.float32); d = {"line": i + 1, "win": w, "voc_rel_db": db(c) - vs, "mix_rel_db": db(cut(m, w)) - ms}
        if words:
            for be in ("gigaam", "whisper"):
                d[be] = " ".join(x for x, _ in asr.BACKENDS[be](c, "ru")) if db(c) - vs > -25 else ""
        out["lines"].append(d)
    return out

res = {}
for arm, (base, name) in ARMS.items():
    sung, fill = windows(base, name)
    g = json.load(open(base / f"guides/{name}_tr1_pexp60fixvib_acc-none_full.json"))
    res[f"{arm}_guide"] = analyse(g["audio"], g["audio"], sung, fill, words=False)
    for s in range(1, 9):
        t = json.load(open(S / f"takes/{arm}_s{s}.json"))
        res[f"{arm}_s{s}"] = analyse(S / f"vocals/{arm}_s{s}.flac", t["audio"], sung, fill)
        print(arm, s, flush=True)
json.dump(res, open(S / "results/fills.json", "w"), ensure_ascii=False, indent=1)
md = ["| arm | fill s | guide mix fill-sung dB | vocal fill-sung dB (median of 8) | mix fill-sung dB (median) | vocal active share of fill (median) | fill windows with audible words GigaAM / Whisper (of 72) | GigaAM / Whisper words in fills, total |", "|" + "---|" * 8]
for arm in ARMS:
    R = [res[f"{arm}_s{s}"] for s in range(1, 9)]
    med = lambda k: st.median(r[k] for r in R)
    md.append(f"| {arm} | {R[0]['fill_s']:.1f} | {res[arm + '_guide']['mix_fill_minus_sung_db']:.0f} | {med('voc_fill_minus_sung_db'):.1f} | {med('mix_fill_minus_sung_db'):.1f} | {med('voc_active_share'):.2f} | "
              + " / ".join(str(sum(bool(l[be]) for r in R for l in r['lines'])) for be in ('gigaam', 'whisper')) + " | "
              + " / ".join(str(sum(len(l[be].split()) for r in R for l in r['lines'])) for be in ('gigaam', 'whisper')) + " |")
md.append("\nWords read in fill windows (arm seed line: GigaAM // Whisper)\n")
for k, r in res.items():
    if k.endswith("guide"): continue
    for l in r["lines"]:
        if l["gigaam"] or l["whisper"]:
            md.append(f"- {k} L{l['line']} ({l['voc_rel_db']:.0f} dB): {l['gigaam']} // {l['whisper']}")
(S / "results/fills.md").write_text("\n".join(md) + "\n")
print("\n".join(md[:8]))

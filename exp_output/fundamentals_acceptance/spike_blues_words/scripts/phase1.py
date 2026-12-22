"""spike_blues_words Phase 1: per-line, per-word ASR of the guide and the covers, with the ASR run on each SCORE LINE'S OWN time
window (so repeated AAB lines cannot be mis-aligned by the harness's global alignment), plus per-word score features
(duration, notes, position, stress beat) and per-word acoustics (level, 3-8 kHz share).
Usage (repo root): bash scripts/music_eval/uvrun.sh python -I SCRIPT SONG  (SONG = blues | jazz)  -> results/p1_<song>.json
Windows: line start-0.3 s .. line end+0.5 s on the separated vocal (covers) or the dry guide (guide)."""
import json, sys, re
from pathlib import Path
import numpy as np, librosa, soundfile as sf
sys.path.insert(0, "/home/newub/w/vamp-interface")
from scripts.music_eval import asr, completeness as comp
from scripts.music_eval.textnorm import normalise
R = Path("/home/newub/w/vamp-interface"); F = R / "exp_output/fundamentals_acceptance"; S = F / "spike_blues_words"
song = sys.argv[1]
import os
PADB, PADA = float(os.environ.get("PADB", 0.3)), float(os.environ.get("PADA", 0.5)); TAG = os.environ.get("P1TAG", song)
CFG = {"blues": dict(build=F / "blues/cover/builds/blues_ru_a1_tr1_pexp60fixvib",
                     guide=F / "spike_thin_band/guides/blues_ru_a1_tr1_pexp60fixvib_acc-none_full.json",
                     lyr=F / "lyrics/umka_blues.ru.txt", pre="bl_s", beat=1.0),
       "jazz": dict(build=F / "jazz/cover/builds/jazz_ru_a1_tr5_pexp60fixvib",
                    guide=F / "spike_jazz_words/guides/jazz_ru_a1_tr5_pexp60fixvib_acc-none_full.json",
                    lyr=R / "data/song_spec/lyrics/umka_jazz.ru.txt", pre="jz_s", beat=None)}[song]
g = json.load(open(CFG["guide"])); g0 = json.load(open(str(CFG["guide"]).replace("_full.json", ".json"))); shift = g0["shift_s"]; bpm = g0["bpm"]; beat_s = 60.0 / bpm
score = json.load(open(CFG["build"] / "logs/score.json"))
# lyric file -> per word: stressed syllable index, n syllables
words_ly = []
for raw in CFG["lyr"].read_text(encoding="utf-8").splitlines():
    l = raw.strip()
    if not l or l.startswith("#") or l.lower().startswith("lang:") or re.fullmatch(r"\[[^\]]*\]", l): continue
    ws = []
    for tok in l.split():
        sy = tok.split("-"); st = [i for i, s in enumerate(sy) if "+" in s]
        w = normalise(tok.replace("+", "").replace("-", ""), "ru")
        if w: ws.append({"w": w[0], "nsyl": len(sy), "stress": st[0] if st else None})
    words_ly.append(ws)
# score words
sw = {}
for n in score["vocal"]:
    if n["kind"] == "breath": continue
    d = sw.setdefault(n["word"], {"word": n["word"], "line": n["line"], "notes": [], "text": None})
    d["notes"].append(n)
    if n["kind"] == "word" and n["lyric"] != "+" and d["text"] is None: d["text"] = n["lyric"]
W = []
for k in sorted(sw):
    d = sw[k]; ns = d["notes"]; on = min(n["onset_q"] for n in ns); off = max(n["onset_q"] + n["dur_q"] for n in ns)
    d["t0"] = on * beat_s - shift; d["t1"] = off * beat_s - shift
    d["n_notes"] = len(ns); d["n_syl"] = len({n["syllable"] + str(i) for i, n in enumerate(ns) if n["kind"] in ("word", "cont")})
    d["dur_s"] = d["t1"] - d["t0"]; d["longest_note_s"] = max(n["dur_q"] for n in ns) * beat_s
    d["melisma"] = any(n["kind"] == "melisma" for n in ns)
    d["pitch_mean"] = float(np.mean([n["pitch"] for n in ns]))
    d["onset_q"] = on; d["onset_beat_frac"] = round((on % 1.0), 3)
    d["notes"] = None; W.append(d)
lines = {}
for d in W: lines.setdefault(d["line"], []).append(d)
# attach lyric info: a score word may fuse a clitic ("сфлешкой" = "с" + "флешкой"); its ref tokens are the lyric tokens it covers
swords = {w["i"]: w for w in score["words"]}
for li, ws in lines.items():
    ly = words_ly[li]; j = 0
    for i, d in enumerate(ws):
        sm = swords[d["word"]]; target = normalise(sm["text"], "ru")[0]; toks = []; acc = ""
        while acc != target:
            assert j < len(ly), (li, target); toks.append(ly[j]["w"]); acc += ly[j]["w"]; j += 1
            assert target.startswith(acc), (li, target, acc)
        d["refs"] = toks; d["ref"] = " ".join(toks); marked = sm["marked"]; d["nsyl_lyric"] = marked.count("-") + 1
        d["stress_idx"] = sm["stress"]
        d["pos"] = "first" if i == 0 else ("last" if i == len(ws) - 1 else "mid")
        d["syl_dur_mean_s"] = d["dur_s"] / max(d["nsyl_lyric"], 1)
    assert j == len(ly), (li, j, len(ly))
LW = {li: (min(d["t0"] for d in ws), max(d["t1"] for d in ws)) for li, ws in lines.items()}
def load16(p):
    y, _ = librosa.load(p, sr=16000, mono=True); return y
def hf_feats(y16, t0, t1):
    a, b = int(max(t0, 0) * 16000), int(max(t1, 0) * 16000); x = y16[a:b]
    if len(x) < 400: return None
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2; f = np.fft.rfftfreq(len(x), 1 / 16000)
    tot = X.sum() + 1e-12; hf = X[(f >= 3000) & (f <= 8000)].sum()
    return {"rms_db": float(10 * np.log10(np.mean(x ** 2) + 1e-12)), "hf_share_db": float(10 * np.log10(hf / tot + 1e-12))}
def analyse(label, path):
    y = load16(path); out = {"label": label, "lines": [], "words": []}
    for be in ("gigaam", "whisper"):
        fn = asr.BACKENDS[be]
        for li, ws in sorted(lines.items()):
            t0, t1 = LW[li]; clip = y[int(max(t0 - PADB, 0) * 16000):int((t1 + PADA) * 16000)].astype(np.float32)
            hyp = [w for w, _ in fn(clip, "ru")]
            ref = [t for d in ws for t in d["refs"]]; own = [i for i, d in enumerate(ws) for _ in d["refs"]]
            _, pairs = comp.wlcs(ref, hyp); kept = {i for i, _ in pairs}
            out["lines"].append({"be": be, "line": li, "hyp": " ".join(hyp), "cov": len(kept) / len(ref)})
            for i, d in enumerate(ws):
                ks = [k for k in range(len(ref)) if own[k] == i]
                out["words"].append({"be": be, "line": li, "i": i, "ref": d["ref"], "kept": sum(k in kept for k in ks) / len(ks)})
    # acoustics per word
    out["acoustic"] = [{"line": d["line"], "ref": d["ref"], **(hf_feats(y, d["t0"], d["t1"]) or {})} for d in W]
    return out
res = {"song": song, "words": [{k: v for k, v in d.items()} for d in W], "line_windows": LW, "runs": {}}
cache = S / f"results/p1_{TAG}.json"
if cache.exists(): res["runs"] = json.load(open(cache))["runs"]
todo = [("guide", g["audio"])] + [(f"{CFG['pre']}{s}", S / f"vocals/{CFG['pre']}{s}.flac") for s in range(1, 9)]
for lab, p in todo:
    if lab in res["runs"] or not Path(p).exists(): continue
    res["runs"][lab] = analyse(lab, p); print(lab, "done", flush=True)
    json.dump(res, open(cache, "w"), indent=1, ensure_ascii=False)

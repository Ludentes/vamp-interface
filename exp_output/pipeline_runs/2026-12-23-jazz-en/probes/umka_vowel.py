"""How did ACE sing the first vowel of 'Umka' in our earlier English covers: OOM (UW) or UM (AH)? Whisper's spelling cannot say.
Per take: MFCC-like log-mel envelope of the middle half of every sung note, on the separated vocal (harness cache). References are
the same take's own notes whose dictionary vowel is UW/UH ('oo' class) or AH/AA/AO ('uh' class); LDA (shrinkage), pitch removed by a linear
fit. Reported: leave-one-word-out accuracy on the references (does the measure work?), then the class of each 'Umka' note.
Control: the guide's own vocal, which sings UW M K AH.  Usage: umka_vowel.py ARCHIVE BUILD CELL SEEDS ..."""
import hashlib, json, sys, warnings
from pathlib import Path
import librosa, mido, numpy as np
warnings.simplefilter("ignore")
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
A, B, cell, seeds = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4].split(",")
sc = json.loads((B / "logs/score.json").read_text()); ph = json.loads(next(B.glob("openutau/vocal*_vib.phonemes.json"), B / "openutau/vocal.phonemes.json").read_text())["notes"]
wd = {w["i"]: w["text"] for w in sc["words"]}; V = [(v, i) for i, v in enumerate(sc["vocal"]) if v["kind"] != "breath"]
vow = {}
for w in sc["words"]:
    vs = [x["Phoneme"].split("/")[-1].upper() for i in w["notes"] for x in ph[i]["phonemes"] if x["Phoneme"].split("/")[-1] in "aa ae ah ao aw ay eh er ey ih iy ow oy uh uw ax".split()]
    if len(vs) == len(w["notes"]): vow.update(dict(zip(w["notes"], vs)))
def midi(p):
    t, on, o = 0, {}, []
    for m in mido.MidiFile(p):
        t += m.time
        if m.type == "note_on" and m.velocity: on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on: o.append((on.pop(m.note), t, m.note))
    return sorted(o)
def run(label, audio, N, dry=False):
    if dry: y, sr = librosa.load(audio, sr=16000)
    else:
        z = np.load(Path("exp_output/music_eval/cache/sep") / f"{hashlib.sha256(Path(audio).read_bytes()).hexdigest()}.npz"); k = next(k for k in z.files if "voc" in k)
        x = z[k].astype(np.float32); x = x.mean(0) if x.ndim > 1 and x.shape[0] < 3 else x.mean(1) if x.ndim > 1 else x; y, sr = librosa.resample(x, orig_sr=44100, target_sr=16000), 16000
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=160, n_mels=24, fmin=150, fmax=4500), top_db=None)
    X, C, W, P = [], [], [], []
    assert len(N) == len(V), (len(N), len(V))
    for (a, b, p), (v, i) in zip(N, V):
        s = M[:, int((a + .25 * (b - a)) * 100):int((a + .75 * (b - a)) * 100) + 1]
        if s.shape[1] < 3 or i not in vow: continue
        f = s.mean(1); t = wd[v["word"]]; um = t.startswith("umka") and v["kind"] == "word"
        X.append(f - f.mean()); P.append(p); W.append(t); C.append("?" if um else "oo" if vow[i] in ("UW", "UH") else "uh" if vow[i] in ("AH", "AA", "AO") and not t.startswith("umka") else "-")
    X, P, C, W = np.array(X), np.array(P, float), np.array(C), np.array(W); G = np.c_[np.ones(len(P)), P]; r = C != "?"
    X = X - G @ np.linalg.lstsq(G[r], X[r], rcond=None)[0]; r = (C == "oo") | (C == "uh"); f = lambda t: LDA(solver="lsqr", shrinkage="auto", priors=[.5, .5]).fit(X[t], C[t])
    hit = {c: [] for c in ("oo", "uh")}
    for w in set(W[r]):
        m = f(r & (W != w))
        for c, q in zip(C[r & (W == w)], m.predict(X[r & (W == w)])): hit[c].append(c == q)
    q = f(r).predict_proba(X[C == "?"])[:, 0]
    print(f"{label}: references oo {np.mean(hit['oo']):.2f} of {len(hit['oo'])} right, uh {np.mean(hit['uh']):.2f} of {len(hit['uh'])}; 'Umka' as OO: {(q > .5).sum()} of {len(q)}  p(oo) {' '.join(f'{x:.2f}' for x in q)}", flush=True)
    return (q > .5).sum(), len(q), np.mean(hit["oo"]), np.mean(hit["uh"])
z = json.loads((A / f"takes/{cell}_s{seeds[0]}.json").read_text()); N0 = midi(z["score_midi"])
g = json.loads(Path(z["guide"]).read_text()); G0 = json.loads(Path(g["base"]).read_text())
P0 = [(ph[i]["note_ms"] / 1000, ph[i]["note_end_ms"] / 1000) for _, i in V]
run("guide (dry vocal)", B / "audio/vocal_dry.wav" if (B / "audio/vocal_dry.wav").exists() else G0["vocal_stem"], [(a, b, n[2]) for (a, b), n in zip(P0, N0)], dry=True)
R = [run(f"{cell}_s{s}", (t := json.loads((A / f"takes/{cell}_s{s}.json").read_text()))["audio"], midi(t["score_midi"])) for s in seeds]
print(f"TOTAL {cell}: 'Umka' as OO {sum(r[0] for r in R)} of {sum(r[1] for r in R)}; reference accuracy oo {np.mean([r[2] for r in R]):.2f}, uh {np.mean([r[3] for r in R]):.2f}")

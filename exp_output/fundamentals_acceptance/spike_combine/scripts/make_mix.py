"""spike_combine arm M (CPU): mix = V1 vocal stem + D2 instrumental (separator output), at the D2 take's own vocal-to-band level.
Vocal stems: spike_combine/vocals/v1_sN.flac (V1 take), spike_carve_bass/vocals/d2_sN.flac; instrumentals in _inst/.
Level: gain on the V1 vocal so that its RMS over the sung windows (score note spans) equals the D2 vocal's RMS there relative to the D2
instrumental's RMS over the same windows (i.e. keeps the D2 vocal-to-band ratio). Writes mix/m_k3_sN.flac (peak-limited by scaling the
whole mix if peak > 0.98) and alignment lags to results/align.json:
 per phrase (score notes grouped by gaps >= 0.25 s (the score has ten 0.3 s line gaps, none longer)): cross-correlation lag (ms, search +-200 ms) of onset-strength envelopes of
 (a) V1 vocal vs D2 instrumental (the brief's measure), (b) V1 vocal vs D2 vocal (drift of the same voice line), (c) V1 mix vs D2 mix.
 Positive lag = the first signal is later than the second. Run: .venv-music/bin/python make_mix.py (repo root)"""
import json, numpy as np, soundfile as sf, librosa, mido
from pathlib import Path
R = Path("/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance"); T = R / "spike_combine"
SC = R / "spike_carve_bass/guides/jazz_ru_a1_tr5_pexp60fixvib_d2_acc-texture_full_score_sung.mid"
SR, HOP = 22050, 128; FPS = SR / HOP
def notes(path):
    mf = mido.MidiFile(path); t = 0.0; tempo = 500000; on = {}; out = []
    for m in mido.merge_tracks(mf.tracks):
        if m.time: t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
        if m.type == "set_tempo": tempo = m.tempo
        elif m.type == "note_on" and m.velocity > 0: on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on: out.append((on.pop(m.note), t))
    return sorted(out)
N = notes(SC)
phr = []; cur = [N[0][0], N[0][1]]
for a, b in N[1:]:
    if a - cur[1] > 0.25: phr.append(tuple(cur)); cur = [a, b]
    else: cur[1] = max(cur[1], b)
phr.append(tuple(cur))
def load(p):
    y, sr = sf.read(p, always_2d=True); return y.mean(1), sr
def env(y, sr):
    y2 = librosa.resample(y, orig_sr=sr, target_sr=SR); e = librosa.onset.onset_strength(y=y2, sr=SR, hop_length=HOP); return e
def lag(e1, e2, t0, t1, maxms=200):
    i0, i1 = int(t0 * FPS), int(t1 * FPS); m = int(maxms / 1000 * FPS)
    a = e1[i0:i1]; best = None
    a = a - a.mean()
    if a.std() < 1e-6: return None
    res = []
    for L in range(-m, m + 1):
        b = e2[i0 - L:i1 - L] if i0 - L >= 0 and i1 - L <= len(e2) else None  # e1[i] vs e2[i-L]: L>0 means e1 later
        if b is None or len(b) != len(a): res.append(-9); continue
        b = b - b.mean(); res.append(float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    k = int(np.argmax(res)); return (k - m) / FPS * 1000, res[k]
sung = np.zeros(1); out = {}
for s in range(1, 9):
    v1v, sr = load(T / f"vocals/v1_s{s}.flac"); d2v, _ = load(R / f"spike_carve_bass/vocals/d2_s{s}.flac")
    d2i, _ = load(R / f"spike_carve_bass/vocals/_inst/d2_s{s}.flac")
    n = min(len(v1v), len(d2v), len(d2i)); v1v, d2v, d2i = v1v[:n], d2v[:n], d2i[:n]
    mask = np.zeros(n, bool)
    for a, b in N: mask[int(a * sr):int(b * sr)] = True
    rms = lambda x: float(np.sqrt((x[mask] ** 2).mean()) + 1e-12)
    ratio = rms(d2v) / rms(d2i); g = ratio * rms(d2i) / rms(v1v)  # V1 vocal scaled to ratio*inst: g = rms(d2v)/rms(v1v)
    g = rms(d2v) / rms(v1v)
    mix = v1v * g + d2i; pk = float(np.abs(mix).max()); sc = 0.98 / pk if pk > 0.98 else 1.0; mix *= sc
    sf.write(T / f"mix/m_k3_s{s}.flac", mix.astype(np.float32), sr, subtype="PCM_24")
    ev1, ed2i, ed2v = env(v1v, sr), env(d2i, sr), env(d2v, sr)
    ev1m = env(v1v * g + d2i * 0 + d2i, sr); ed2m = env(d2v + d2i, sr)
    rows = []
    for (a, b) in phr:
        la = lag(ev1, ed2i, a, b); lb = lag(ev1, ed2v, a, b); lc = lag(ev1m, ed2m, a, b)
        rows.append({"t0": round(a, 2), "t1": round(b, 2), "vocal_v1_vs_inst_d2_ms": la and [round(la[0], 1), round(la[1], 2)],
                     "vocal_v1_vs_vocal_d2_ms": lb and [round(lb[0], 1), round(lb[1], 2)], "mix_v1_vs_mix_d2_ms": lc and [round(lc[0], 1), round(lc[1], 2)]})
    out[f"m_k3_s{s}"] = {"gain": round(g, 3), "vocal_to_band_db": round(20 * np.log10(ratio), 2), "scale_for_peak": round(sc, 3), "phrases": rows}
    print(s, "gain", round(g, 3), "ratio_db", round(20 * np.log10(ratio), 2), "peak scale", round(sc, 3), flush=True)
json.dump({"n_phrases": len(phr), "phrases": phr, "seeds": out}, open(T / "results/align.json", "w"), indent=1)

"""spike_remix (CPU): remix D2 takes from separated stems. Arms: r0 (vocal+inst, 0 dB), r4 (+4 dB vocal), r8 (+8 dB),
m4 (V1 vocal scaled as spike_combine's M, then +4 dB, over D2 instrumental). Each mix scaled to the D2 take's own peak.
Stems: spike_carve_bass/vocals/d2_sN.flac, _inst/d2_sN.flac; V1 vocals spike_combine/vocals/v1_sN.flac.
Writes mix/<arm>_k3_sN.flac, results/levels.json. Run: bash scripts/music_eval/uvrun.sh python -I <this> (repo root)"""
import json, numpy as np, soundfile as sf, mido
from pathlib import Path
R = Path("/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance"); T = R / "spike_remix"
SC = R / "spike_carve_bass/guides/jazz_ru_a1_tr5_pexp60fixvib_d2_acc-texture_full_score_sung.mid"
def notes(path):
    mf = mido.MidiFile(path); t = 0.0; tempo = 500000; on = {}; out = []
    for m in mido.merge_tracks(mf.tracks):
        if m.time: t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
        if m.type == "set_tempo": tempo = m.tempo
        elif m.type == "note_on" and m.velocity > 0: on[m.note] = t
        elif m.type in ("note_off", "note_on") and m.note in on: out.append((on.pop(m.note), t))
    return sorted(out)
N = notes(SC)
def load(p):
    y, sr = sf.read(p, always_2d=True); return y.mean(1), sr
db = lambda d: 10 ** (d / 20)
lv = {}
for s in range(1, 9):
    d2v, sr = load(R / f"spike_carve_bass/vocals/d2_s{s}.flac"); d2i, _ = load(R / f"spike_carve_bass/vocals/_inst/d2_s{s}.flac")
    v1v, _ = load(R / f"spike_combine/vocals/v1_s{s}.flac")
    take, _ = load(R / f"spike_carve_bass/audio/cover/d2_k3_s{s}_00001.flac"); tpk = float(np.abs(take).max())
    n = min(len(d2v), len(d2i), len(v1v)); d2v, d2i, v1v = d2v[:n], d2i[:n], v1v[:n]
    mask = np.zeros(n, bool)
    for a, b in N: mask[int(a * sr):int(b * sr)] = True
    rms = lambda x: float(np.sqrt((x[mask] ** 2).mean()) + 1e-12)
    g = rms(d2v) / rms(v1v)
    arms = {"r0": d2v + d2i, "r4": d2v * db(4) + d2i, "r8": d2v * db(8) + d2i, "m4": v1v * g * db(4) + d2i}
    lv[s] = {"take_peak": round(tpk, 3), "v1_gain": round(g, 3), "d2_vocal_to_band_db": round(20 * np.log10(rms(d2v) / rms(d2i)), 2)}
    for k, m in arms.items():
        m = m * (tpk / (np.abs(m).max() + 1e-12)); lv[s][k + "_vocal_to_band_db"] = round(20 * np.log10(rms(d2v if k != "m4" else v1v * g * db(4)) * (db(4) if k in ("r4",) else db(8) if k == "r8" else 1) / rms(d2i)) , 2) if k != "m4" else None
        sf.write(T / f"mix/{k}_k3_s{s}.flac", m.astype(np.float32), sr, subtype="PCM_24")
    print(s, lv[s], flush=True)
json.dump(lv, open(T / "results/levels.json", "w"), indent=1)

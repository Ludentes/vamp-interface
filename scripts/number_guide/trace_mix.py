"""The guide mix around «флешки» with real numbers: levels, one carved cell, the 200 ms windows. Rebuilds the guide exactly as nobass_guide.py does and checks it against the file.
  PYTHONPATH=. .venv-music/bin/python scripts/number_guide/trace_mix.py OUT.npz        also OUT.json"""
import json, sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf
from scipy.ndimage import maximum_filter, uniform_filter
from scripts.music_symbolic import guide as G
R = Path("exp_output/pipeline_runs/2026-12-23-jazz"); B = R / "builds/jazz_ru_v6_chiA"; out = Path(sys.argv[1]); db = lambda x: 20 * np.log10(x + 1e-12)
score = json.loads((B / "logs/score.json").read_text()); notes = G.sung_notes(G.midi_notes(B / "midi/vocal_plain.mid"), score); meta = json.loads((R / "guides/jazz_ru_v6_chiA_d_acc-texture.json").read_text())
ref, _ = sf.read(meta["audio"]); ref = ref[:, 0]; total, t0 = len(ref), meta["shift_s"]; fade = np.ones(total); fade[-2 * G.SR:] = np.linspace(1, 0, 2 * G.SR)
load = lambda p: (lambda y: np.pad(y[int(round(t0 * G.SR)):][:total], (0, max(0, total - len(y[int(round(t0 * G.SR)):])))))(librosa.load(p, sr=G.SR, mono=True)[0])
full = load(next((B / "final/stems").glob("*_piano.flac"))); comp = load(R / "stems/jazz_ru_v6_chiA_comp_piano.flac"); v = load(next((B / "final/stems").glob("*_vocal_dry.flac")))
acc = comp * (0.89 / (np.max(np.abs(full)) + 1e-9)) * fade; dr = G.electro_drums(score, notes, v, t0, total) * fade; voice = G.norm(v); band = .5 * acc + dr / (np.max(np.abs(v)) + 1e-9) * .89
car = G.carve(voice, band); mix = G.norm(voice + car); print("rebuilt guide vs file: corr", np.corrcoef(mix, ref)[0, 1], "max diff", np.abs(mix - ref).max())
st = lambda x: librosa.stft(x, n_fft=G.CARVE_N_FFT, hop_length=G.CARVE_HOP); V, Bd, Cr = np.abs(st(voice)), np.abs(st(band)), np.abs(st(car)); Mv = np.sqrt(maximum_filter(uniform_filter(V ** 2, size=(9, 1)), size=(1, 19))); tgt = Mv * 10 ** -.5
fr = lambda t: int(round(t * G.SR / G.CARVE_HOP)); f = librosa.fft_frequencies(sr=G.SR, n_fft=G.CARVE_N_FFT); gain = np.minimum(1, tgt / (Bd + 1e-12)); a, b = 3.98, 5.29      # the word: from ф to the end of ки
gain = np.minimum(gain, uniform_filter(np.where(((f >= 250) & (f <= 8000))[:, None], gain, 1.), size=(3, 3)))      # carve() also turns down the neighbours of a cut cell
W = slice(fr(a), fr(b)); lane = (f >= 250) & (f <= 8000); cut = (gain[lane][:, W] < .9999).mean()
t = fr(4.32); rows = []
for hz in (400, 1500, 3000, 5000, 6500, 100, 12000): k = int(np.argmin(np.abs(f - hz))); rows.append(dict(hz=round(float(f[k])), voice=float(Mv[k, t]), band=float(Bd[k, t]), target=float(tgt[k, t]), gain=float(gain[k, t]) if lane[k] else 1., after=float(Cr[k, t]), voice_raw=float(V[k, t])))
# busiest moment for the band inside the word: a cymbal hit
E = Bd[lane][:, W].sum(0); t2 = W.start + int(E.argmax()); k2 = int(np.argmax(np.where(lane, Bd[:, t2] / (Mv[:, t2] + 1e-9) * (Bd[:, t2] > .2), 0))); cell = dict(t=t2 * G.CARVE_HOP / G.SR, hz=float(f[k2]), voice=float(Mv[k2, t2]), band=float(Bd[k2, t2]), target=float(tgt[k2, t2]), gain=float(gain[k2, t2]), after=float(Cr[k2, t2]))
bp = lambda x, lo, hi: G.rms(G._band_pass(x, lo, hi)[int(a * G.SR):int(b * G.SR)]); lev = {n: {"voice_db": db(bp(voice, lo, hi)), "band_before_db": db(bp(band, lo, hi)), "band_after_db": db(bp(car, lo, hi))} for n, (lo, hi) in {"30-250": (30, 250), **G.GATE_BANDS}.items()}
J = {"corr": float(np.corrcoef(mix, ref)[0, 1]), "peak_voice_raw": float(np.abs(v).max()), "norm_gain": float(.89 / np.abs(v).max()), "levels_word": lev, "cells_4.32s": rows, "cymbal_cell": cell, "share_cut_in_lane": float(cut), "share_cut_over_1db": float((gain[lane][:, W] < 10 ** -.05).mean()), "clearance": G.clearance(voice, car), "clearance_uncarved": G.clearance(voice, band), "final_gain": float(.89 / np.abs(voice + car).max()), "samples": mix[int(4.32 * G.SR):int(4.32 * G.SR) + 8].tolist()}
np.savez(out, V=V, B=Bd, C=Cr, voice=voice.astype(np.float32), band=band.astype(np.float32), car=car.astype(np.float32), mix=mix.astype(np.float32)); out.with_suffix(".json").write_text(json.dumps(J, indent=1)); print(json.dumps(J))

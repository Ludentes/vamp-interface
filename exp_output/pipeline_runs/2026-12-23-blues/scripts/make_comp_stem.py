"""Scratch (spike_carve_bass): comping-only piano stem for the jazz swung build. Renders the walking-bass notes (pitch <= 47;
the build's LH 'walk' 34-46 + the final 39, comping starts at 48) of midi/piano.mid with the build's own sfizz+Salamander
call, then applies the build's stage_mix piano path (latency shift, HP30 + peak 2.8k, the SAME piano gain, plate send),
so the bass sits at exactly the level it has inside the full piano stem. Also reproduces the FULL stem from piano_raw.wav
as a control (correlation with the stored stem). Run from repo root with .venv-music/bin/python."""
import json, subprocess, sys
from pathlib import Path
import mido, numpy as np, soundfile as sf
REPO = Path("/home/newub/w/vamp-interface"); sys.path.insert(0, str(REPO))
from scripts.music_symbolic.build import SFIZZ, SALAMANDER, SR, child_env
from scripts.music_symbolic import stages_audio as SA
import pedalboard as pb
ANSWER_VEL = 104   # blues: the band answers must be heard under a carved guide (written at 58)
N = sys.argv[1]; B = REPO / f"exp_output/pipeline_runs/2026-12-23-blues/builds/{N}"
T = REPO / "exp_output/pipeline_runs/2026-12-23-blues"
mix = json.load(open(B / "logs/mix.json"))
m = mido.MidiFile(B / "midi/piano.mid")
# keep non-note messages; drop note_on/off of pitch >= 48 (accumulating delta times)
tr = mido.MidiTrack(); acc = 0
for t in m.tracks:
    pass
out = mido.MidiFile(ticks_per_beat=m.ticks_per_beat)
for t in m.tracks:
    nt = mido.MidiTrack(); carry = 0
    for msg in t:
        carry += msg.time
        if msg.type in ("note_on", "note_off") and msg.note < 48:
            continue
        if msg.type == "note_on" and msg.velocity == 58:   # the written answers (patterns.render melody notes)
            msg = msg.copy(velocity=ANSWER_VEL)
        nt.append(msg.copy(time=carry)); carry = 0
    out.tracks.append(nt)
mid = T / f"stems/{N}_comp.mid"; out.save(mid)
print("bass notes", sum(1 for x in mido.merge_tracks(out.tracks) if x.type == "note_on" and x.velocity > 0))
raw_b = T / f"stems/{N}_comp_raw.wav"
subprocess.run([str(SFIZZ), "--sfz", str(SALAMANDER), "--midi", str(mid), "--wav", str(raw_b), "-s", str(SR)],
               env=child_env(), stdout=open(T / f"logs/{N}_sfizz_comp.log", "w"), stderr=subprocess.STDOUT, check=True)
def stem(raw):
    p, sr = sf.read(str(raw), always_2d=True, dtype="float32"); assert sr == SR
    p = p.T; k = int(round(mix["piano_shift_ms"] / 1000 * SR))
    p = np.concatenate([p[:, k:], np.zeros((2, k), np.float32)], axis=1)
    pp = pb.Pedalboard([pb.HighpassFilter(30), pb.PeakFilter(2800, -2.0, 1.0)])(p, SR)
    ps = pp * 10 ** (mix["piano_gain_db"] / 20)
    rv = mix["reverb"]
    pw = SA.reverb_send(ps, rv["piano_predelay_s"], rv) * 10 ** (rv["piano_send_db"] / 20)
    n = min(ps.shape[1], pw.shape[1]); s = ps[:, :n] + pw[:, :n]
    end = int(mix["length_s"] * SR); s = s[:, :end]
    fade = int(SA.FADE_S * SR); s[:, -fade:] *= np.linspace(1, 0, fade) ** 2
    return s
full = stem(B / "audio/piano_raw.wav"); bass = stem(raw_b)
ref, _ = sf.read(str(next((B / "final/stems").glob("*_piano.flac"))), always_2d=True); ref = ref.T
n = min(full.shape[1], ref.shape[1])
print("control full-stem repro: corr", float(np.corrcoef(full[0, :n], ref[0, :n])[0, 1]), "rms ratio",
      float(np.sqrt((full[0, :n] ** 2).mean() / (ref[0, :n] ** 2).mean())))
rms = lambda x: float(np.sqrt((x ** 2).mean()))
print("bass/full rms dB", 20 * np.log10(rms(bass[:, :n]) / rms(full[:, :n])))
sf.write(T / f"stems/{N}_comp_piano.flac", bass.T, SR, subtype="PCM_24")
json.dump({"bass_over_full_rms_db": float(20 * np.log10(rms(bass[:, :n]) / rms(full[:, :n])))}, open(T / f"results/{N}_comp_stem.json", "w"))

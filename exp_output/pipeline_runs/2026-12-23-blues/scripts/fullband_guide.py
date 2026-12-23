"""Carved guide with the whole piano (boogie bass kept) and the band's answers raised, for a blues. The comping-only
guide (nobass_guide.py) leaves digital silence between the chords, and ACE copies it as dropouts.
Usage: fullband_guide.py BUILD NAME OUT --acc texture   (repo root, PYTHONPATH=.)"""
import subprocess, sys
from pathlib import Path
import librosa, mido, numpy as np
from scripts.music_symbolic import guide as G
from scripts.music_symbolic.build import SFIZZ, SALAMANDER, SR, child_env
T = Path("exp_output/pipeline_runs/2026-12-23-blues"); N = Path(sys.argv[1]).name; ANSWER_VEL = 104
m = mido.MidiFile(Path(sys.argv[1]) / "midi/piano.mid"); k = 0
for t in m.tracks:
    for i, x in enumerate(t):
        if x.type == "note_on" and x.velocity == 58: t[i] = x.copy(velocity=ANSWER_VEL); k += 1
mid, wav = T / f"stems/{N}_full.mid", T / f"stems/{N}_full_raw.wav"; m.save(mid); print("answers raised", k)
subprocess.run([str(SFIZZ), "--sfz", str(SALAMANDER), "--midi", str(mid.resolve()), "--wav", str(wav.resolve()), "-s", str(SR)],
               env=child_env(), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
def bp(build, t_from, total):
    y, _ = librosa.load(wav, sr=G.SR, mono=True); y = y[int(round(t_from * G.SR)):][:total]
    return np.pad(y, (0, total - len(y)))
G.build_piano = bp
sys.argv = ["guide"] + sys.argv[1:]; G.main()

"""Probes for scripts/music_spec/adherence.py measure()/align(), at the f0-track level (bypasses pYIN).

Run: cd REPO && uv run --no-project --with numpy --with librosa --with pronouncing python -I exp_output/song_spec/review/repro-studio/adherence_probes.py
"""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
import numpy as np
from scripts.music_spec.adherence import measure, spec_track, FPS
from scripts.music_spec.spec import load_draft

spec = load_draft(REPO / "data/song_spec/reference/silent_night.abc")
ref, line = spec_track(spec)
N = len(ref)

def report(name, sung):
    m = measure(spec, ref, line, sung)
    voiced = float((~np.isnan(sung)).mean())
    print(f"{name:42s} voiced={voiced:.2f} pitch={m['pitch']:.3f} oct_free={m['pitch_octave_free']:.3f} "
          f"cov={m['coverage']:.3f} timing={m['timing_s']:.3f} shift={m['shift_semitones']:+.0f} tempo={m['tempo_ratio']}")
    return m

print("spec frames", N, "voiced share", float((~np.isnan(ref)).mean()))
report("exact", ref.copy())
report("silent", np.full(N, np.nan))
for k in (1, 2, 3, 5, 7):
    report(f"exact transposed +{k}", ref + k)

# staccato: each note voiced only for its first 15% of frames
st = np.full(N, np.nan)
for n in spec.notes:
    a = int(spec.seconds(n.onset) * FPS); b = int(spec.seconds(n.onset + n.dur) * FPS)
    k = max(1, int((b - a) * 0.15)); st[a:a + k] = n.pitch
report("staccato 15% voiced, right pitches", st)

# one frame per note
one = np.full(N, np.nan)
for n in spec.notes:
    a = int(spec.seconds(n.onset) * FPS); one[a] = n.pitch
report("one voiced frame per note", one)

# nonsense: fast repeated chromatic run (each pitch 2 frames), same length, no relation to the song
pcs = np.arange(60, 72)
chrom = np.repeat(np.tile(pcs, N // 24 + 1), 2)[:N].astype(float)
report("chromatic run (unrelated)", chrom)

# the same chromatic run, but voiced only 20% of the time
c2 = chrom.copy(); c2[np.arange(N) % 10 >= 2] = np.nan
report("chromatic run, 20% voiced", c2)

# a drone on the tonic
report("tonic drone", np.full(N, 60.0 + spec.tonic))

# the right melody, rendered 2x longer with a 20 s silent intro (typical full-song render)
pad = int(20 * FPS)
slow = np.concatenate([np.full(pad, np.nan), np.repeat(ref, 2)])
report("exact, 0.5x tempo, 20 s intro", slow)

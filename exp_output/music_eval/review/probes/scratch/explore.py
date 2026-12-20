import numpy as np
from scripts.music_eval import pitch as P
NOTES = [(1 + 0.5 * i, 1.45 + 0.5 * i, p) for i, p in enumerate([60, 62, 64, 65, 67, 65, 64, 62, 60, 67, 64, 60] * 3)]
def _f0_from_notes(notes, dur, shift=0.0):
    c = P.score_contour(notes, int(dur / P.HOP_S), P.HOP_S) + shift
    return 440 * 2 ** ((c - 69) / 12)
for sh in (0, -0.02, 0.02, -0.1, 0.3):
    r = P.melody(_f0_from_notes(NOTES, 20, sh), NOTES)
    print("shift", sh, r["transpose_st"], r["pitch_acc_50c"], r["pitch_acc_50c_transp"], r["chroma_acc_50c"])
rng = np.random.default_rng(3)
pitches = [p for *_, p in NOTES]
for s in range(5):
    perm = rng.permutation(pitches)
    other = [(a, b, int(q)) for (a, b, _), q in zip(NOTES, perm)]
    r = P.melody(_f0_from_notes(other, 20), NOTES)
    print("shuffled", r["pitch_acc_50c"], r["voicing_recall"], r["dtw_off_diagonal_share"])
# constant pitch drone at the median note
dr = [(a, b, 64) for a, b, _ in NOTES]
print("drone", P.melody(_f0_from_notes(dr, 20), NOTES)["pitch_acc_50c"])
import librosa
orig = librosa.sequence.dtw
for name, kw in (("band0.05", dict(band_rad=0.05)), ("penalty", dict(weights_add=np.array([0, 0.3, 0.3])))):
    def patched(C, global_constraints=True, band_rad=0.25, kw=kw):
        args = dict(C=C, global_constraints=True, band_rad=band_rad); args.update(kw)
        return orig(**args)
    librosa.sequence.dtw = patched
    rng = np.random.default_rng(3)
    vals = []
    for s in range(5):
        perm = rng.permutation(pitches)
        other = [(a, b, int(q)) for (a, b, _), q in zip(NOTES, perm)]
        vals.append(P.melody(_f0_from_notes(other, 20), NOTES)["pitch_acc_50c"])
    st = [(a * 1.1, b * 1.1, p) for a, b, p in NOTES]
    print(name, "shuffled", vals, "good", P.melody(_f0_from_notes(NOTES, 20), NOTES)["pitch_acc_50c"], "stretch", P.melody(_f0_from_notes(st, 22), NOTES)["pitch_acc_50c"])
librosa.sequence.dtw = orig

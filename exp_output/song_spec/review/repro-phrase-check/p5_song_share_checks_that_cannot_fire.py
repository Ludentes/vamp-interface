"""Shows that the song-level share check for 'share_final_strong' can never fire (its corpus 10th percentile is 0, the check is v < p10), and how drafts with every line ending off the beat pass it."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec.phrase_check import SONG_SHARES, Phrase, PNote, Song, check, load_calibration

cal = load_calibration()
for feat, _ in SONG_SHARES:
    ref = cal["song"].get(feat)
    print(f"{feat:22s} p10 {np.percentile(ref, 10):.3f}  min {ref[0]:.3f}  -> can fire only if v < p10")
# a song: 4 lines, every line ends on an off-beat note (weight 0.25), on 1, held with a rest
ph = [Phrase([PNote(1, 62, 1.0, "T"), PNote(1, 60, 0.25, "T")], 2.0, 2.0) for _ in range(4)]
r = check(Song("offbeat", 0, False, ph), cal)
print("share_final_strong =", r["song_features"]["share_final_strong"])
print("any strong-beat finding:", any("strong beat" in f for f in r["findings"]))

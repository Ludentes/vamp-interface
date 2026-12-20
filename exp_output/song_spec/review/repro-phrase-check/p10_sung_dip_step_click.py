"""Shows the syllable 'dip' in render_preview.sung_segment switching on as a step (35 % gain drop in one sample) at each note onset: the largest sample-to-sample jump sits at the onset, a click."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec.render_preview import SR, sung_segment

n = SR
pitch = np.full(n, 64.0)               # a repeated pitch: E4, E4 (the case the dip exists for)
mask = np.zeros(n, bool); mask[0] = True; mask[n // 2] = True
y = sung_segment(pitch, mask, 0.3)
dy = np.abs(np.diff(y))
k = n // 2
print("max |dy| around the 2nd onset (+-2 samples):", float(dy[k - 2:k + 2].max()))
print("typical max |dy| in the held part (0.2-0.45 s):", float(dy[int(0.2 * SR):int(0.45 * SR)].max()))
print("gain just before / at onset:", 1.0, "->", 1 - 0.35)

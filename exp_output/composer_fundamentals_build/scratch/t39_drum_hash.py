"""The electro drum stem's hash before drums.py gained velocities and new voices (Task 39 pin, captured at b5bb0b52).
The same hit list and call live in tests/music_symbolic/test_patterns.py::test_electro_drum_render_byte_identical."""
import hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.music_symbolic import drums
hits = [(float(q), "kick") for q in range(16)] + [(float(q), "clap") for q in range(1, 16, 2)]
y = drums.render(hits, lambda q: q * 0.48, 22050, int(8.5 * 22050), t0=0.1)
print(hashlib.sha256(y.tobytes()).hexdigest())

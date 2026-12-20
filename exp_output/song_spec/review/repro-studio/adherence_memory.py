"""Peak memory of adherence.align for a full-length song (3 min spec vs 240 s YuE2 render)."""
import resource, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
import numpy as np
from scripts.music_spec.adherence import align, FPS
rng = np.random.default_rng(0)
N, M = int(180 * FPS), int(240 * FPS)
ref = rng.integers(60, 72, N).astype(float); ref[rng.random(N) < 0.2] = np.nan
sung = rng.integers(60, 72, M).astype(float); sung[rng.random(M) < 0.3] = np.nan
t = time.time(); wp = align(ref, sung)
print(f"N={N} M={M} path={len(wp)} {time.time()-t:.1f}s peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB")

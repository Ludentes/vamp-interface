"""Self-cover start source: an ACE take (default: this archive's A0-cell seed-5 take) cropped/padded to the A0 guide's
exact sample count, written as a guide JSON (guides/self_src.json) so run_cover.py --start-guide can use it.
Usage: python make_self_source.py [TAKE_AUDIO]"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
ARCH = Path(__file__).resolve().parents[1]
REPO = ARCH.parents[1]
g = json.loads((REPO / "exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_full.json").read_text())
src = Path(sys.argv[1]) if len(sys.argv) > 1 else next((ARCH / "audio/cover").glob("A0rerun_s5_*.flac"))
x, sr = sf.read(src, always_2d=True)
assert sr == 48000, sr
n = int(round(g["seconds"] * sr))
x = np.pad(x[:n], ((0, max(0, n - len(x))), (0, 0)))
out = ARCH / "guides/self_src_guide.flac"
sf.write(out, x.astype(np.float32), sr)
meta = dict(g, name="self_src", audio=str(out), kind=f"ACE take {src.name}", source_take=str(src))
(ARCH / "guides/self_src.json").write_text(json.dumps(meta, indent=1))
print(json.dumps({"src": str(src), "samples_in": len(x), "samples_out": n}))

"""Run exp_output/ace_direct/scripts/encode_codes.py (ACE VAE + tokenizer on CPU) on this archive's clips: its source is
executed with CLIPS/OUT pointed here (runpy's returned globals are a copy, so patching them after the run fails).
Run: CUDA_VISIBLE_DEVICES="" ACE_DIRECT_CROP_S=40 nice -n 15 ~/w/ComfyUI/.venv/bin/python -I shift_encode.py [clip ...]"""
import sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]
src_path = A.parents[0] / "ace_direct/scripts/encode_codes.py"
src = src_path.read_text()
src = src.replace('CLIPS = HERE / "audio" / "clips"', f'CLIPS = __import__("pathlib").Path({str(A / "audio/clips")!r})')
src = src.replace('OUT = HERE / "audio" / "codes"', f'OUT = __import__("pathlib").Path({str(A / "audio/codes")!r})')
assert str(A) in src
sys.argv[0] = str(src_path)
exec(compile(src, str(src_path), "exec"), {"__name__": "__main__", "__file__": str(src_path)})

"""Apply the build's vocal chain (scripts/music_symbolic/stages_audio.vocal_chain, de-esser on) to a dry render,
no reverb: the 'after our chain' point for timbre.py.  usage: chain_only.py IN.wav OUT.wav [--no-deess]"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import soundfile as sf
from scripts.music_symbolic.stages_audio import vocal_chain
y, sr = sf.read(sys.argv[1], always_2d=True, dtype="float32")
with tempfile.TemporaryDirectory() as td:
    out = vocal_chain(y.mean(1), "--no-deess" not in sys.argv, td, Path(td))
sf.write(sys.argv[2], out, sr, subtype="FLOAT")

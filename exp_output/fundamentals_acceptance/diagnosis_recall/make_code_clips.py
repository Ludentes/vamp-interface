"""Write ACE-probe clips (stereo 48 kHz .npy into exp_output/ace_direct/audio/clips/) for each guide: the band mix
rebuilt as guide.py mixes it, and the same guide's voice alone (norm(v), as --acc none). Control: the rebuilt band mix
must match the guide FLAC on disk (correlation printed). Usage: python make_code_clips.py TAG=GUIDE_JSON ..."""
import json, sys
from pathlib import Path
import numpy as np, librosa, soundfile as sf
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from scripts.music_symbolic import guide as G
OUT = ROOT / "exp_output/ace_direct/audio/clips"
def norm(x): return x / (np.max(np.abs(x)) + 1e-9)
for arg in sys.argv[1:]:
    tag, p = arg.split("=", 1); m = json.load(open(p)); b = Path(m["build"])
    t0, total = float(m["shift_s"]), int(float(m["seconds"]) * G.SR)
    score = json.loads((b / "logs/score.json").read_text())
    notes = G.sung_notes(G.midi_notes(b / "midi/vocal_plain.mid"), score)
    v, _ = librosa.load(m["vocal_stem"], sr=G.SR, mono=True); v = v[int(round(t0 * G.SR)):][:total]; v = np.pad(v, (0, total - len(v)))
    acc = G.build_piano(b, t0, total); fade = np.ones(total); fade[-int(2 * G.SR):] = np.linspace(1, 0, int(2 * G.SR)); acc *= fade
    d = G.electro_drums(score, notes, v, t0, total) * fade if score.get("drums") else 0
    mix = norm(norm(v) + 0.5 * norm(acc) + (d / (np.max(np.abs(v)) + 1e-9) * 0.89))
    disk, sr = sf.read(m["audio"]); disk = disk.mean(1) if disk.ndim == 2 else disk
    n = min(len(disk), len(mix)); c = np.corrcoef(disk[:n], mix[:n])[0, 1]
    print(f"{tag}: rebuilt vs disk guide corr {c:.4f}, sr {sr}")
    for kind, x in (("band", mix), ("voice", norm(v))):
        y = librosa.resample(x.astype(np.float32), orig_sr=G.SR, target_sr=48000) if G.SR != 48000 else x.astype(np.float32)
        np.save(OUT / f"fa_{tag}_{kind}.npy", np.stack([y, y]).astype(np.float32))

"""Guide probe: do the drums sit under the vocal? Rebuilds the electro guide's parts with guide.py's own functions
(dry vocal stem, the build's piano stem = bass and stabs, synthesized kick/clap) and reports, over the sung region,
the RMS of drums and of accompaniment relative to the vocal in the final mix's proportions, and checks the
reconstruction against the saved guide audio (max abs difference), so the numbers describe the file ACE gets.
Usage (harness env): python drums_level.py GUIDE.json [GUIDE.json ...]   (the guide.py JSON, not the _full copy)
"""
import json, math, sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_symbolic import guide as G  # noqa: E402

for gj in sys.argv[1:]:
    g = json.loads(Path(gj).read_text())
    build = Path(g["build"])
    score = json.loads((build / "logs/score.json").read_text())
    notes = G.sung_notes(G.midi_notes(build / "midi/vocal_plain.mid"), score)
    t_from, total = g["shift_s"], int(round(g["seconds"] * G.SR))
    acc = G.build_piano(build, t_from, total)
    fade = np.ones(total); fade[-int(2.0 * G.SR):] = np.linspace(1, 0, int(2.0 * G.SR))
    acc *= fade
    v, _ = librosa.load(g["vocal_stem"], sr=G.SR, mono=True)
    v = np.pad(v[int(round(t_from * G.SR)):][:total], (0, max(0, total - len(v[int(round(t_from * G.SR)):][:total]))))
    d = G.electro_drums(score, notes, v, t_from, total) * fade
    vm = G.norm(v); am = 0.5 * G.norm(acc); dm = d / (np.max(np.abs(v)) + 1e-9) * 0.89
    mix = G.norm(vm + am + dm)
    saved, _ = sf.read(g["audio"], always_2d=True)
    saved = saved.mean(1)[:total]
    a, b = int((notes[0][0] - t_from) * G.SR), int((notes[-1][1] - t_from) * G.SR)
    db = lambda x: 20 * math.log10(G.rms(x[a:b]) / G.rms(vm[a:b]))
    print(json.dumps({"guide": g["name"], "drums_vs_vocal_db": round(db(dm), 2), "accomp_vs_vocal_db": round(db(am), 2),
                      "reconstruction_max_abs_diff": float(np.max(np.abs(mix[:len(saved)] - saved)))}))

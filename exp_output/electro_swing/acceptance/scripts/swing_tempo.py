"""Score-level swing for an electro_swing build (render stage, after the timing spike): replace the build's flat tempo
map by a swung one and rewrite piano.mid, so the vocal (OpenUtau), the piano stem (bass, stabs) and every later stage
render with the second eighth of each beat delayed. The first eighth of each beat plays at bpm*(1+r)/(2r), the
second at bpm*(1+r)/2 (r = long/short ratio), so every beat still lasts 60/bpm s: beats, bars, the kick and clap (on
beats) and the guide's bar-aligned start are unchanged; only off-beat events move (to r/(1+r) of the beat).

build.stage_tempo forces a flat map for electro_swing; this runs after `--to tempo` and before `--from vocal`.
The flat map is kept in tempo.json as tempo_map_straight; choice becomes "swing<r>".
Usage: python swing_tempo.py BUILD_DIR [--ratio 1.5]       (build env: exp_output/music_symbolic/probes/uvrun.sh)
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_symbolic import midi_io, tempo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("build")
ap.add_argument("--ratio", type=float, default=1.5)
a = ap.parse_args()
b = Path(a.build)
tl_path = b / "logs/tempo.json"
tl = json.loads(tl_path.read_text())
assert tl["tempo_map"] == [[0.0, tl["tempo_map"][0][1]]] or "tempo_map_straight" in tl, "expects the flat electro map"
straight = tl.get("tempo_map_straight", tl["tempo_map"])
bpm = straight[0][1]
sc = json.loads((b / "logs/score.json").read_text())
end_q = sc["form"]["song_quarters"]
r = a.ratio
first = r / (1 + r)
fast, slow = bpm / (2 * (1 - first)), bpm / (2 * first)
tm = []
for k in range(int(end_q) + 8):          # a few beats past the end so tails keep the pattern
    tm += [(float(k), slow), (k + 0.5, fast)]
f0, f1 = tempo.q_to_sec_fn(straight), tempo.q_to_sec_fn(tm)
assert all(abs(f0(q) - f1(q)) < 1e-9 for q in range(0, int(end_q) + 1)), "beats must not move"
assert abs(f1(0.5) - first * 60 / bpm) < 1e-9
tl.update({"tempo_map_straight": straight, "tempo_map": tm, "choice": f"swing{r:g}",
           "swing": {"ratio": r, "first_eighth_bpm": slow, "second_eighth_bpm": fast, "script": str(Path(__file__).name)}})
midi_io.write_piano(b / "midi/piano_mapped.mid", tm, b / "midi/piano.mid", [])
tl_path.write_text(json.dumps(tl, indent=1))
print(json.dumps({"build": str(b), "ratio": r, "changes": len(tm), "offbeat_s": round(f1(0.5), 4),
                  "beat_s": round(f1(1.0), 4), "end_s": round(f1(end_q), 3)}))

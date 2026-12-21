"""Probe (step 7): the build's score, perform and tempo stages on an electro_swing copy of en_S2, then the mix
stage's drum stem against a stand-in vocal (noise over the sung region): the drums must sit 6 LU under it.
Writes exp_output/electro_swing/probes/out/drum_stem_level/ (audio gitignored).

Usage: uv run --no-project --with numpy --with music21 --with miditoolkit --with mido --with pronouncing \
    --with pyloudnorm --with soundfile --with scipy --with pedalboard python exp_output/electro_swing/probes/drum_stem_level.py
"""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_symbolic import build, stages_audio  # noqa: E402

OUT = REPO / "exp_output/electro_swing/probes/out/drum_stem_level"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / ".gitignore").write_text("*\n!.gitignore\n!*/\n!*/result.json\n")   # keep only the results
    src = REPO / "data/song_spec/drafts/staged/en_S2"
    for ext in (".abc", ".lyrics.json"):
        shutil.copy(src.with_suffix(ext), OUT / f"es{ext}")
    side = json.loads((OUT / "es.lyrics.json").read_text())
    side["style"] = "electro_swing"
    (OUT / "es.lyrics.json").write_text(json.dumps(side))
    a = SimpleNamespace(no_breaths=False, transpose=None, tessitura=None, accomp_rule="auto", from_stage="score",
                        tempo="phrase", seed=0)
    ctx = build.Ctx(OUT / "es.abc", OUT / "build", a)
    for st in (build.stage_score, build.stage_perform, build.stage_tempo):
        st(ctx)
    tl = ctx.read_log("tempo")
    n = int((tl["duration_s"] + 2) * build.SR)
    reg = stages_audio.active_region(ctx, n)
    v = np.zeros((2, n), np.float32)
    v[:, reg] = 0.1 * np.random.default_rng(0).standard_normal((2, reg.stop - reg.start))
    lu_v = stages_audio.lufs(v[:, reg].T)
    ds, g = stages_audio.drum_stem(ctx, n, reg, lu_v)
    lu_d = stages_audio.lufs(ds[:, reg].T)
    import soundfile as sf
    sf.write(OUT / "drums.wav", ds.T, build.SR)
    res = {"tempo_choice": tl["choice"], "tempo_flag": tl["tempo_flag"], "pedal": tl["pedal"],
           "vocal_lufs": round(lu_v, 2), "drums_lufs": round(lu_d, 2), "vocal_minus_drums_lu": round(lu_v - lu_d, 2),
           "drums_gain_db": round(g, 2), "kicks": ctx.read_log("score")["accompaniment_rules"]["kicks"]}
    print(json.dumps(res))
    (OUT / "result.json").write_text(json.dumps(res, indent=1))
    return 0 if abs(res["vocal_minus_drums_lu"] - 6.0) < 0.1 and tl["choice"] == "flat" else 1


if __name__ == "__main__":
    sys.exit(main())

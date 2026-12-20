"""Re-run only the mix stage of a built song (or of a variant's vocal over the build's piano) with another reverb
setting, for the reverb/metallic study.

    uvrun.sh python remix.py SONG NAME [--vocal RUN_DIR] [--reverb JSON] [--freeverb]

Writes exp_output/music_symbolic/ru_diction/runs/SONG/mix_NAME/ (final/, logs/mix.json, variant.json with the
build's clips so asr_score.py can score the master).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
BASE = REPO / "exp_output/music_symbolic"
DICTION = BASE / "ru_diction"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("name")
    ap.add_argument("--vocal", default=None, help="variant run dir whose vocal_dry.wav replaces the build's")
    ap.add_argument("--reverb", default=None, help="JSON overriding stages_audio.REVERB")
    ap.add_argument("--freeverb", action="store_true")
    ap.add_argument("--lu", type=float, default=None, help="vocal over piano (LU), default the build's 6")
    a = ap.parse_args()
    base = BASE / f"{a.song}_v1"   # experiments run on the v1 builds (tempo map, piano), kept as *_v1
    out = DICTION / "runs" / a.song / f"mix_{a.name}"
    for d in ("logs", "audio", "midi"):
        (out / d).mkdir(parents=True, exist_ok=True)
    score_log = json.loads((base / "logs/score.json").read_text())
    for f in ("logs/tempo.json", "midi/piano.mid", "audio/piano_raw.wav"):
        shutil.copy(base / f, out / f)
    vsrc = Path(a.vocal) / "audio/vocal_dry.wav" if a.vocal else base / "audio/vocal_dry.wav"
    shutil.copy(vsrc, out / "audio/vocal_dry.wav")
    transpose = score_log["form"]["transpose_semitones"]
    if a.vocal:
        transpose = json.loads((Path(a.vocal) / "variant.json").read_text())["transpose"]
    from scripts.music_symbolic import build, stages_audio
    if a.reverb:
        stages_audio.REVERB = {**stages_audio.REVERB, **json.loads(a.reverb)}
    ns = argparse.Namespace(no_breaths=False, transpose=transpose, voice_config=None, seed=0, tempo="phrase",
                            vocal_over_piano_lu=a.lu, whisper_model="large-v3-turbo",
                            reverb="freeverb" if a.freeverb else "plate")
    ctx = build.Ctx(REPO / score_log["draft"], out, ns)
    res = stages_audio.stage_mix(ctx)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from variant import clips_for
    name = ctx.draft.stem
    meta = {"song": a.song, "name": f"mix_{a.name}", "lang": ctx.song.lang, "clips": clips_for(ctx),
            "wav": str(out / "final" / f"{name}.flac"), "mix": res,
            "reverb": "freeverb" if a.freeverb else stages_audio.REVERB, "vocal_from": str(vsrc)}
    (out / "variant.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

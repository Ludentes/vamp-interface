"""Register a finished build for the ASR scorer: writes ru_diction/runs/SONG/<TAG>_dry and <TAG>_master
variant.json (clips from the build's own tempo map, the dry vocal stem and the mastered flac).

    bash exp_output/music_symbolic/probes/uvrun.sh python final_meta.py BUILD_DIR SONG TAG
e.g. final_meta.py exp_output/music_symbolic/ru_s5 ru_s5 final_v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
DICTION = REPO / "exp_output/music_symbolic/ru_diction"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument("song")
    ap.add_argument("tag")
    a = ap.parse_args()
    from scripts.music_symbolic import build
    from variant import clips_for
    b = (REPO / a.build).resolve()
    s = json.loads((b / "logs/score.json").read_text())
    ns = argparse.Namespace(no_breaths=False, transpose=s["form"]["transpose_semitones"], voice_config=None, seed=0,
                            tempo="phrase", vocal_over_piano_lu=None, whisper_model="large-v3-turbo", reverb="plate",
                            tessitura="default")
    ctx = build.Ctx(REPO / s["draft"], b, ns)
    clips = clips_for(ctx)
    stem = ctx.draft.stem
    for kind, wav in (("dry", b / "final/stems" / f"{stem}_vocal_dry.flac"), ("master", b / "final" / f"{stem}.flac")):
        out = DICTION / "runs" / a.song / f"{a.tag}_{kind}"
        out.mkdir(parents=True, exist_ok=True)
        meta = {"song": a.song, "name": out.name, "build": str(b.relative_to(REPO)), "lang": ctx.song.lang,
                "transpose": s["form"]["transpose_semitones"], "pitch_median": None, "clips": clips, "wav": str(wav)}
        (out / "variant.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

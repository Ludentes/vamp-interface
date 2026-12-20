"""Re-render only the vocal stage of a built song with a variant setting; write clips.json for the ASR scorer.

    bash exp_output/music_symbolic/probes/uvrun.sh python -m exp_output.music_symbolic.ru_diction.probes.variant \
        SONG NAME [--shift N] [--config JSON-string] [--singer NAME]

SONG is a build under exp_output/music_symbolic/ (ru_s5, ru_S3, en_s5, en_S2). --shift is relative to that build's
transposition. The tempo map is the build's own (logs/tempo.json): it is in quarters, so it does not depend on the
key. Output: exp_output/music_symbolic/ru_diction/runs/SONG/NAME/ (vocal_dry.wav copied to ru_diction/audio/).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
BASE = REPO / "exp_output/music_symbolic"
DICTION = BASE / "ru_diction"


def clips_for(ctx) -> list[dict]:
    from scripts.music_symbolic import qc
    from scripts.music_symbolic.build import tempo_fn
    song = ctx.song
    f = tempo_fn(ctx)
    lyr = REPO / json.loads(ctx.draft.with_suffix(".lyrics.json").read_text())["lyrics"]
    refs = qc.lyric_lines(lyr)
    return [{"line": li, "s0": max(0.0, f(a) - 0.3), "s1": f(b) + 0.6, "ref": refs[li]}
            for li, (a, b) in enumerate(song.line_spans)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("name")
    ap.add_argument("--shift", type=int, default=0)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--draft", default=None, help="another draft with the same melody (e.g. umka_v2 lyrics)")
    a = ap.parse_args(argv)
    base = BASE / f"{a.song}_v1"   # experiments run on the v1 builds (tempo map, piano), kept as *_v1
    score_log = json.loads((base / "logs/score.json").read_text())
    draft = REPO / (a.draft or score_log["draft"])
    out = DICTION / "runs" / a.song / a.name
    (out / "logs").mkdir(parents=True, exist_ok=True)
    shutil.copy(base / "logs/tempo.json", out / "logs/tempo.json")
    cfg = json.loads(a.config)
    # experiments state every setting they change against the pre-study render: no pipeline defaults leak in
    cfg.setdefault("curves", {})
    (out / "voice_config.json").write_text(json.dumps(cfg, ensure_ascii=False))
    from scripts.music_symbolic import build, stages_audio
    ns = argparse.Namespace(no_breaths=False, transpose=score_log["form"]["transpose_semitones"] + a.shift,
                            voice_config=str(out / "voice_config.json"), seed=0, tempo="phrase",
                            vocal_over_piano_lu=None, whisper_model="large-v3-turbo")
    ctx = build.Ctx(draft, out, ns)
    t0 = time.time()
    res = stages_audio.stage_vocal(ctx)
    pitches = [v.pitch for v in ctx.song.vocal if v.kind != "breath"]
    meta = {"song": a.song, "name": a.name, "draft": str(draft.relative_to(REPO)),
            "ou_data": os.environ.get("OU_XDG_DATA", "default"), "shift": a.shift, "transpose": ns.transpose, "config": cfg,
            "pitch_min": min(pitches), "pitch_max": max(pitches), "pitch_median": sorted(pitches)[len(pitches) // 2],
            "lang": ctx.song.lang, "render_s": round(time.time() - t0, 1), "vocal": res,
            "clips": clips_for(ctx), "wav": str(out / "audio/vocal_dry.wav")}
    (out / "variant.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    dst = DICTION / "audio" / f"{a.song}__{a.name}.wav"
    shutil.copy(out / "audio/vocal_dry.wav", dst)
    print(json.dumps({k: meta[k] for k in ("song", "name", "transpose", "pitch_min", "pitch_max", "pitch_median",
                                            "render_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

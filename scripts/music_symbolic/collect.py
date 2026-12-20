"""Collect the built songs: QC comparison table (qc_summary.md/json) and a finals/ folder holding the mastered songs
under descriptive names, with the credits and licences file.

    python -m scripts.music_symbolic.collect exp_output/music_symbolic
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

SONGS = [  # (build dir, role, label, draft, rating)
    # v2 (2026-12-21): umka_v2 lyrics (no named people), median aimed at E4, plate reverb, vocal +8 LU
    ("ru_s5", "final", "umka_ru", "data/song_spec/drafts/umka_v2/ru_s5.abc", "melody approved, 4.9"),
    ("en_s5", "final", "umka_en", "data/song_spec/drafts/umka_v2/en_s5.abc", "melody approved, 4.6"),
    ("ru_S3", "candidate", "umka_ru_alt", "data/song_spec/drafts/umka_v2/ru_S3.abc", "unrated"),
    ("en_S2", "candidate", "umka_en_alt", "data/song_spec/drafts/umka_v2/en_S2.abc", "unrated"),
    # voice candidates (2026-12-21): the same v2 build sung by Awata Weak v3, mode "mature" (see ru_diction/report.md)
    ("ru_s5_awata", "voice_candidate", "umka_ru_awata", "data/song_spec/drafts/umka_v2/ru_s5.abc", "A/B: other voice"),
    ("en_s5_awata", "voice_candidate", "umka_en_awata", "data/song_spec/drafts/umka_v2/en_s5.abc", "A/B: other voice"),
    # v1 (2026-12-20), kept for A/B: original lyrics, old key rule, Freeverb at -13 dB, vocal +6 LU
    ("ru_s5_v1", "v1", "umka_ru", "data/song_spec/drafts/yue2/ru_s5.abc", "A/B: previous final"),
    ("en_s5_v1", "v1", "umka_en", "data/song_spec/drafts/yue2/en_s5.abc", "A/B: previous final"),
    ("ru_S3_v1", "v1", "umka_ru_alt", "data/song_spec/drafts/staged/ru_S3.abc", "A/B: previous candidate"),
    ("en_S2_v1", "v1", "umka_en_alt", "data/song_spec/drafts/staged/en_S2.abc", "A/B: previous candidate"),
]

CREDITS = """# Credits and licences: Umka songs, symbolic route (2026-12-20)

Vocal: CHiAKi (DiffSinger)

- **CHiAKi v1.8.1** (DiffSinger voicebank), rendered unmodified through OpenUtau's own DiffSinger renderer. Its
  terms (`terms.txt` in the voicebank) allow making and selling works and use inside singing-voice editors;
  extracting its weights to train, merge or port them is forbidden (not done). Credit line as above.
- **Salamander Grand Piano V3** by Alexander Holm, SFZ edition (sfzinstruments/SalamanderGrandPiano),
  licensed CC-BY 3.0. Credit: "Piano: Salamander Grand Piano by Alexander Holm (CC-BY 3.0)".
- **Pianist Transformer** (yhj137/pianist-transformer-rendering): the piano performance (velocities, timing,
  pedal); Apache-2.0.
- **sfizz** (SFZ player, `sfizz_render`): BSD-2-Clause.
- **OpenUtau** (headless, library use through our harness): MIT.
- Lyrics, melodies and chords: the vamp-interface song spec drafts listed in `README.md`; accompaniment, mix and
  master by `scripts/music_symbolic` (this repository).

Voice candidates `*_awata_*` only: "Vocal: Awata Weak (DiffSinger)", **Awata Weak DS v3** by HHS_kt
(github.com/hhskt/Awata_Weak), "Commercial Use of Voicebank Allowed: Yes", no other terms published; rendered with
the OpenVPI community vocoder it ships with, whose page allows commercial use of output. Not yet used in a final.

No RVC voice conversion is used: the only RVC voice we have (Sayano.pth) has no licence and is internal-test only.
"""


def row(base: Path, d: str) -> dict:
    out = base / d
    q = json.loads((out / "qc.json").read_text())
    t = json.loads((out / "logs" / "tempo.json").read_text())
    v = json.loads((out / "logs" / "vocal.json").read_text())
    s = json.loads((out / "logs" / "score.json").read_text())
    m = json.loads((out / "logs" / "mix.json").read_text())
    tm = t["metrics"][t["choice"]]
    return {
        "song": d, "pass": q["pass"], "failed": [k for k, ok in q["checks"].items() if not ok],
        "seconds": q["master"]["seconds"], "key": s["form"]["key"], "bars": s["form"]["bars"],
        "lufs": q["master"]["lufs"], "tp": q["master"]["true_peak_dbtp"], "mp3_tp": q.get("mp3", {}).get("true_peak_dbtp"),
        "clipped": q["master"]["clipped_samples"], "clicks_master": q["clicks"]["master"]["in_signal"],
        "clicks_vocal": q["clicks"]["vocal_dry"]["in_signal"],
        # the gate's split (qc.excused_split); None for a qc.json written before it
        "clicks_master_excused": len(q["clicks"]["master"]["excused"]) if "excused" in q["clicks"]["master"] else None,
        "clicks_master_gated": len(q["clicks"]["master"]["gated"]) if "gated" in q["clicks"]["master"] else None,
        "wer_dry": q["whisper"]["vocal_dry"]["summary"]["wer"], "cer_dry": q["whisper"]["vocal_dry"]["summary"]["cer_mean"],
        "wer_master": q["whisper"]["master"]["summary"]["wer"], "cer_master": q["whisper"]["master"]["summary"]["cer_mean"],
        "worst_line_cer_dry": max(r["cer"] for r in q["whisper"]["vocal_dry"]["lines"]),
        "voiced": q["pitch"]["voiced_fraction"], "cents": q["pitch"]["median_abs_cents"],
        "piano_vs_map_ms": q["sync"]["piano_vs_map"].get("median_signed_ms"),
        "vocal_vs_map_ms": q["sync"]["vocal_vs_map"].get("median_abs_ms"),
        "vocal_minus_piano_ms": q["sync"]["vocal_minus_piano_shared"].get("median_signed_ms"),
        "vocal_minus_piano_p95": q["sync"]["vocal_minus_piano_shared"].get("p95_abs_ms"),
        "stress_overrides": v["overrides"]["changed"], "syllable_mismatches": v["placement"]["syllable_note_mismatches"],
        "rubato_body_pct": tm.get("body_range_pct"), "jitter_p95_pct": tm["neighbour_jitter_pct_p95"],
        "line_end_rit_pct": tm["line_end_tempo_vs_median_pct"], "pedal": t["pedal"],
        "piano_shift_ms": round(m["piano_shift_ms"], 1), "deesser": m["deesser"],
    }


def main(base: str) -> int:
    base = Path(base)
    fin = base / "finals"
    fin.mkdir(exist_ok=True)
    (fin / ".gitignore").write_text("*.wav\n*.flac\n*.mp3\n*.ogg\n")
    rows, readme = [], ["# Umka songs, symbolic route: the rendered files", "",
                        "Mastered at -14 LUFS / -1 dBTP. Audio is git-ignored; rebuild with `../reproduce.sh`.", "",
                        "| File | Role | Draft | Rating | QC |", "|---|---|---|---|---|"]
    for d, role, label, draft, rating in SONGS:
        if not (base / d / "qc.json").exists():
            continue
        r = row(base, d)
        r.update(role=role, label=label, draft=draft, rating=rating)
        rows.append(r)
        stem = Path(draft).stem                              # the build names its files after the draft
        for ext in ("flac", "mp3"):
            src = base / d / "final" / f"{stem}.{ext}"
            if src.exists():
                shutil.copyfile(src, fin / f"{label}_{role}_{d}.{ext}")
        readme.append(f"| `{label}_{role}_{d}.flac` / `.mp3` | {role} | `{draft}` | {rating} | "
                      f"{'pass' if r['pass'] else 'FAIL: ' + ', '.join(r['failed'])} |")
    (fin / "CREDITS.md").write_text(CREDITS)
    # The ACE references are placed in finals/ by hand (collect does not produce them): listed only when present.
    for lang in ("ru", "en"):
        ref = f"umka_{lang}_ace_reference_best_of_16.flac"
        if (fin / ref).exists():
            readme.append(f"| `{ref}` | reference | ACE-Step 1.5 turbo, umka verse + chorus, seed 115 picked by the "
                          "lyric-coverage score among 16 (`exp_output/ace_aas/`) | — | — |")
    readme += ["", "v2 vs v1 (what changed and why): `ru_diction/report.md`.",
               "", "Stems (vocal with reverb, piano with reverb, dry vocal) are in `../<song>/final/stems/`.",
               "Credits and licences: `CREDITS.md`."]
    (fin / "README.md").write_text("\n".join(readme) + "\n")
    (base / "qc_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    cols = ["song", "role", "pass", "seconds", "key", "lufs", "tp", "mp3_tp", "clipped", "clicks_master",
            "clicks_master_excused", "clicks_master_gated",
            "wer_dry", "cer_dry", "wer_master", "cer_master", "worst_line_cer_dry", "voiced", "cents",
            "piano_vs_map_ms", "vocal_vs_map_ms", "vocal_minus_piano_ms", "vocal_minus_piano_p95", "stress_overrides",
            "rubato_body_pct", "jitter_p95_pct", "line_end_rit_pct", "pedal", "piano_shift_ms", "deesser"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r.get(c)) for c in cols) + " |" for r in rows]
    (base / "qc_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))

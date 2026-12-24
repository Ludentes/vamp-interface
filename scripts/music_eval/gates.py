"""Pass/fail gates per dimension. Thresholds come from the validation runs in exp_output/music_eval/report.md
(section *Gates*), which gives the evidence and the confidence of each. A metric that is absent (no lyrics, no
score, model failed) is skipped, not failed; a song with no detected vocal fails `vocal_present` and the
structure/start gates (structure and start set the whole song as gap/intro).

Tiers: "gate" = validated by degradations and by a human verdict; "provisional" = threshold set in-sample from a
single human verdict (n = 1), expect to move it; "content" = checks fidelity to the lyric sheet, not how good the
song sounds (Kirill rated a take with one dropped line "all in all good").
"""
from __future__ import annotations

# name: (dimension, metric path in res["dims"], op, threshold, languages or None, tier)
GATES = {
    "intelligibility_en": ("intelligibility", "intelligibility.word_recall", ">=", 0.70, ("en",), "gate"),
    "intelligibility_ru": ("intelligibility", "intelligibility.word_recall", ">=", 0.55, ("ru",), "provisional"),
    "no_skipped_line": ("completeness", "completeness.skipped_lines", "<=", 0, None, "content"),
    "no_repeated_line": ("completeness", "completeness.repeated_lines", "<=", 0, None, "content"),
    # 1.5: replaces melody_shape (dtw_kappa >= 0.50), which failed songs the listener accepted; wrong tunes reach 0.34 at
    # most (docs/research/2026-12-24-measure-repair.md). Results made before 1.5 have no notes_right: the gate is skipped.
    "melody_notes": ("melody", "melody.notes_right", ">=", 0.75, None, "gate"),
    # so that a voice with three right notes and silence does not pass; set after the data (accepted takes >= 0.96)
    "melody_notes_readable": ("melody", "melody.notes_readable", ">=", 0.75, None, "provisional"),
    "vocal_present": ("structure", "structure.vocal_time_s", ">=", 5.0, None, "gate"),
    "longest_vocal_gap": ("structure", "structure.longest_vocal_gap_s", "<=", 8.0, None, "gate"),
    "dead_air": ("structure", "structure.longest_dead_air_s", "<=", 2.0, None, "gate"),
    "trailing_silence": ("structure", "structure.trailing_silence_s", "<=", 5.0, None, "provisional"),
    "first_vocal": ("start", "start.first_vocal_s", "<=", 15.0, None, "gate"),
    "start_level": ("start", "start.start_mix_rel_db_40", ">=", -4.0, None, "provisional"),
    "register_p90": ("register", "register.f0_p90_midi", "<=", 76.0, None, "provisional"),
    "reverb_decay": ("room", "room.decay_ms", "<=", 400.0, None, "gate"),
    "reverb_late": ("room", "room.decay_ms_late", "<=", 400.0, None, "gate"),
    "metallic_ringing": ("timbre", "timbre.peak_ringing_db", "<=", 12.0, None, "gate"),
    # set on the 1.4 scale; 1.5 reads 0.7-1.9 dB higher, so this is too strict until it is set again by ear
    "metallic_buzz": ("timbre", "timbre.hf_hnr_db", "<=", 8.0, None, "provisional"),
    "clicks": ("artifacts", "artifacts.clicks", "<=", 3, None, "provisional"),
}


def get(dims: dict, path: str):
    cur = dims
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def check(res: dict, gates: dict | None = None) -> dict:
    gates = gates or GATES
    checks = {}
    for name, (dim, path, op, thr, langs, tier) in gates.items():
        if langs and res.get("lang") not in langs:
            continue
        v = get(res["dims"], path)
        if v is None:
            continue
        ok = v >= thr if op == ">=" else v <= thr
        checks[name] = {"dimension": dim, "metric": path.split(".", 1)[1], "value": v, "rule": f"{op} {thr}",
                        "tier": tier, "pass": bool(ok)}
    failed = [k for k, c in checks.items() if not c["pass"]]
    return {"checks": checks, "failed": failed,
            "failed_quality": [k for k in failed if checks[k]["tier"] != "content"]}

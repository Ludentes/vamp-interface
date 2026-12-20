"""Pass/fail gates per dimension. Thresholds come from the validation runs in exp_output/music_eval/report.md
(section *Gates*); each entry names its evidence there. A metric that is absent (no lyrics, no score, model
failed) is skipped, not failed."""
from __future__ import annotations

# name: (dimension, metric path in res["dims"], op, threshold, languages or None)
GATES = {
    "intelligibility_en": ("intelligibility", "intelligibility.word_recall", ">=", 0.70, ("en",)),
    "intelligibility_ru": ("intelligibility", "intelligibility.word_recall", ">=", 0.55, ("ru",)),
    "no_skipped_line": ("completeness", "completeness.skipped_lines", "<=", 0, None),
    "no_repeated_line": ("completeness", "completeness.repeated_lines", "<=", 0, None),
    "melody_pitch": ("melody", "melody.pitch_acc_50c", ">=", 0.60, None),
    "longest_vocal_gap": ("structure", "structure.longest_vocal_gap_s", "<=", 8.0, None),
    "dead_air": ("structure", "structure.longest_dead_air_s", "<=", 2.0, None),
    "outro": ("structure", "structure.outro_s", "<=", 15.0, None),
    "first_vocal": ("start", "start.first_vocal_s", "<=", 15.0, None),
    "start_level": ("start", "start.start_mix_rel_db_40", ">=", -6.0, None),
    "register_p90": ("register", "register.f0_p90_midi", "<=", 76.0, None),
    "reverb_decay": ("room", "room.decay_ms", "<=", 400.0, None),
    "reverb_late": ("room", "room.decay_ms_late", "<=", 400.0, None),
    "metallic_hf_hnr": ("timbre", "timbre.hf_hnr_db", "<=", 6.0, None),
    "clicks": ("artifacts", "artifacts.clicks", "<=", 2, None),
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
    for name, (dim, path, op, thr, langs) in gates.items():
        if langs and res.get("lang") not in langs:
            continue
        v = get(res["dims"], path)
        if v is None:
            continue
        ok = v >= thr if op == ">=" else v <= thr
        checks[name] = {"dimension": dim, "metric": path.split(".", 1)[1], "value": v, "rule": f"{op} {thr}",
                        "pass": bool(ok)}
    return {"checks": checks, "failed": [k for k, c in checks.items() if not c["pass"]]}

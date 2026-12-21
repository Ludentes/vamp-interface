"""Arm registry for the spike: label prefix -> where its takes and harness JSONs live. Seeds 1-4.
A0 and ANCHOR are existing takes (reused, workflow-checked); the rest are this archive's."""
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
S = REPO / "exp_output/spike_no_voice"
GP, RC = REPO / "exp_output/guide_pitch_ru", REPO / "exp_output/ace_ru_cover"
TAIL = "ru_acute_capA_dry_cs1.00_ns2"
A0_GUIDE = GP / "guides/v3b_ru_c1f_pexp60fixvib_full_guide.flac"
SCORE = RC / "guides/v3b_ru_c1f_full_score_sung.mid"   # same file (md5) as every arm's score_sung MIDI
SEEDS = [1, 2, 3, 4]
ARMS = {
    "ANCHOR": (RC, f"v3b_ru_c1f_full_{TAIL}"),            # old flat Awata guide, K=2
    "A0": (GP, f"v3b_ru_c1f_pexp60fixvib_full_{TAIL}"),
    "A0K3": (S, "A0K3"), "CawScar": (S, "CawScar"), "CcarSaw": (S, "CcarSaw"), "CcarScar": (S, "CcarScar"),
    "SELF": (S, "SELF"), "TREF": (S, "TREF"), "CawSsine": (S, "CawSsine"),
}

def takes(arm):
    d, cell = ARMS[arm]
    out = []
    for s in SEEDS:
        a = d / "audio/cover" / f"{cell}_s{s}_00001.flac"
        if a.exists():
            out.append((s, f"{arm}_s{s}", a, d / "results/harness" / f"{cell}_s{s}.json"))
    return out

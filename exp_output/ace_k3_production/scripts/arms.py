"""Arm registry: label -> where each seed's take and harness JSON live. Production cell: cs 1.0, capA_dry, 8 seeds,
ACE-Step 1.5 turbo, harness v1.4. RU = v3b_ru_c1f on the Awata pexp60fixvib guide, acute lyrics; EN = v3b_en_r1f on
the Awata pexp100vib guide, plain lyrics. K = --noise-start.
Reused takes (probes/workflow_check.py must say REUSE OK): RU K=2 s1-4 = guide_pitch_ru, RU K=3 s1-4 = spike_no_voice
A0K3, EN K=2 s1-4 = guide_pitch_p1. Everything else is this archive's (cells RU_K2, RU_K3, EN_K2, EN_K3)."""
from pathlib import Path

ARCH = Path(__file__).resolve().parents[1]
REPO = ARCH.parents[1]
X = REPO / "exp_output"
GP, SNV, P1 = X / "guide_pitch_ru", X / "spike_no_voice", X / "guide_pitch_p1"
LYR = REPO / "data/song_spec/lyrics"
SEEDS = list(range(1, 9))

SONGS = {
    "RU": {"guide_json": GP / "guides/v3b_ru_c1f_pexp60fixvib_full.json",
           "guide_audio": GP / "guides/v3b_ru_c1f_pexp60fixvib_full_guide.flac",
           "score": GP / "guides/v3b_ru_c1f_pexp60fixvib_full_score_sung.mid",
           "lyrics": LYR / "umka.v3b.ru.txt", "lang": "ru", "mode": "acute"},
    "EN": {"guide_json": P1 / "guides/v3b_en_r1f_pexp100vib_full.json",
           "guide_audio": P1 / "guides/v3b_en_r1f_pexp100vib_full_guide.flac",
           "score": P1 / "guides/v3b_en_r1f_pexp100vib_full_score_sung.mid",
           "lyrics": LYR / "umka.v3b.en.txt", "lang": "en", "mode": "plain"},
}
# arm -> (song, K, {seed: (archive, cell)} for reused seeds)
REUSE = {
    "RU_K2": {s: (GP, "v3b_ru_c1f_pexp60fixvib_full_ru_acute_capA_dry_cs1.00_ns2") for s in (1, 2, 3, 4)},
    "RU_K3": {s: (SNV, "A0K3") for s in (1, 2, 3, 4)},
    "EN_K2": {s: (P1, "v3b_en_r1f_pexp100vib_full_en_plain_capA_dry_cs1.00_ns2") for s in (1, 2, 3, 4)},
    "EN_K3": {},
}
ARMS = {a: (a[:2], int(a[-1])) for a in REUSE}


def where(arm, s):
    return REUSE[arm].get(s, (ARCH, arm))


def takes(arm):
    """[(seed, label, audio, harness_json)] for the takes that exist."""
    out = []
    for s in SEEDS:
        d, cell = where(arm, s)
        a = d / "audio/cover" / f"{cell}_s{s}_00001.flac"
        if a.exists():
            out.append((s, f"{arm}_s{s}", a, d / "results/harness" / f"{cell}_s{s}.json"))
    return out

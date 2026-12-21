"""Arm registry: label -> where its takes and harness JSONs live. Seeds 1-4, v3b_ru_c1f, cs 1.0, capA_dry, acute.
AW_K2 / AW_K3 are reused Awata pexp60fixvib takes (probes/workflow_check.py: REUSE OK); OK* are this archive's.
Oktyabrina is a private test only (commercial use needs the author's permission; porting/cloning banned)."""
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
ACE = REPO / "exp_output/guide_singers_ru/ace"
GP, SNV = REPO / "exp_output/guide_pitch_ru", REPO / "exp_output/spike_no_voice"
GS = REPO / "exp_output/guide_singers_ru/guides"
AW_GUIDE = GP / "guides/v3b_ru_c1f_pexp60fixvib_full_guide.flac"
SCORE = REPO / "exp_output/ace_ru_cover/guides/v3b_ru_c1f_full_score_sung.mid"  # same md5 as every arm's score
SEEDS = [1, 2, 3, 4]
# arm: (archive, cell, own guide audio)
ARMS = {
    "AW_K2": (GP, "v3b_ru_c1f_pexp60fixvib_full_ru_acute_capA_dry_cs1.00_ns2", AW_GUIDE),
    "AW_K3": (SNV, "A0K3", AW_GUIDE),
    "OKB_K2": (ACE, "OKB_K2", GS / "v3b_ru_c1f_okt_pexp60vib_var_full_guide.flac"),
    "OKB_K3": (ACE, "OKB_K3", GS / "v3b_ru_c1f_okt_pexp60vib_var_full_guide.flac"),
    "OKA_K2": (ACE, "OKA_K2", GS / "v3b_ru_c1f_okt_pexp60vib_full_guide.flac"),
    "OKA_K3": (ACE, "OKA_K3", GS / "v3b_ru_c1f_okt_pexp60vib_full_guide.flac"),
}


def takes(arm):
    d, cell, _ = ARMS[arm]
    out = []
    for s in SEEDS:
        a = d / "audio/cover" / f"{cell}_s{s}_00001.flac"
        if a.exists():
            out.append((s, f"{arm}_s{s}", a, d / "results/harness" / f"{cell}_s{s}.json"))
    return out

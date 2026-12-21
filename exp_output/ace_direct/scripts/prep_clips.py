"""Stage 1 (.venv-music): cut 69.1 s clips at 48 kHz stereo into audio/clips/*.npy for the code probe.

Same-notes / different-voice, transposed and pitch-shifted variants of the RU s1 l8 guide, ACE takes of it
(K=0 cover, cs 0 plain), and the EN guides with humanised pitch lines. Manifest: results/clips.json.
Run: nice -n 15 .venv-music/bin/python -I exp_output/ace_direct/scripts/prep_clips.py
"""
import json
import pathlib

import librosa
import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[3]
EO = ROOT / "exp_output"
OUT = EO / "ace_direct" / "audio" / "clips"
SR, DUR = 48000, 69.09

RUC = EO / "ace_ru_cover"
RUT = RUC / "audio" / "cover"
ENC = EO / "ace_en_cover"
GP = EO / "guide_pitch_p1"


def take(cell, s):
    return RUT / f"{cell}_s{s}_00001.flac"


CLIPS = {
    # RU s1, 8 lines, F major, vocal median E4: same notes, different sound sources
    "ru_orig": (RUC / "guides/v3_ru_s1_orig_l8_guide.flac", "ru_s1", 0),
    "ru_la": (RUC / "guides/v3_ru_s1_la_l8_guide.flac", "ru_s1", 0),
    "ru_flute": (RUC / "guides/v3_ru_s1_flute_l8_guide.flac", "ru_s1", 0),
    "ru_sine": (RUC / "guides/v3_ru_s1_sine_l8_guide.flac", "ru_s1", 0),
    "ru_t67": (RUC / "guides/v3_ru_s1_t67_orig_l8_guide.flac", "ru_s1", 3),
    # ACE takes, codes-only cover (K=0, cs 1.0, timbre silent) of the orig guide: ACE voice, our notes
    **{f"ru_take_k0_s{s}": (take("v3_ru_s1_orig_l8_ru_acute_capA_dry_cs1.00", s), "ru_s1", 0) for s in (1, 2, 3, 4)},
    # ACE takes from the sine and flute guides (K=0)
    **{f"ru_take_sine_s{s}": (take("v3_ru_s1_sine_l8_ru_acute_capA_dry_cs1.00", s), "ru_s1", 0) for s in (1, 2)},
    # ACE plain (cs 0: guide never used): same lyrics, ACE's own melody -> unrelated-melody baseline
    **{f"ru_take_cs0_s{s}": (take("v3_ru_s1_orig_l8_ru_acute_capA_dry_cs0.00", s), "ru_s1_cs0", None) for s in (1, 2)},
    # EN main song, full guides cut to the first 69 s: E4 vs G4 (+3 st, same voice), and K=1/2/3 takes
    "en_e4": (ENC / "guides/v3_en_c1_full_guide.flac", "en_c1", 0),
    "en_g4": (ENC / "guides/v3_en_c1f_t67_full_guide.flac", "en_c1", 3),
    "en_e4_take_k1_s2": (ENC / "audio/cover/v3_en_c1_full_en_plain_capA_dry_cs1.00_ns1_s2_00001.flac", "en_c1", 0),
    "en_e4_take_k2_s1": (ENC / "audio/cover/v3_en_c1_full_en_plain_capA_dry_cs1.00_ns2_s1_00001.flac", "en_c1", 0),
    "en_e4_take_k2_s2": (ENC / "audio/cover/v3_en_c1_full_en_plain_capA_dry_cs1.00_ns2_s2_00001.flac", "en_c1", 0),
    "en_e4_take_k3_s2": (ENC / "audio/cover/v3_en_c1_full_en_plain_capA_dry_cs1.00_ns3_s2_00001.flac", "en_c1", 0),
    # EN alt song: flat pitch line vs Awata's pitch model (same notes, humanised in-note movement)
    "en_alt_base": (GP / "guides/v3b_en_r1f_base_guide.flac", "en_r1f", 0),
    "en_alt_pexp60": (GP / "guides/v3b_en_r1f_pexp60_guide.flac", "en_r1f", 0),
    "en_alt_pexp100vib": (GP / "guides/v3b_en_r1f_pexp100vib_guide.flac", "en_r1f", 0),
    "en_alt_pexp60_vocal_dry": (GP / "builds/v3b_en_r1f_pexp60/audio/vocal_dry.wav", "en_r1f", 0),
}
SHIFTS = (-2, -1, 1, 2)  # librosa pitch shifts of ru_orig (formants move too)


def load(path):
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.T
    if y.shape[0] == 1:
        y = np.repeat(y, 2, 0)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    n = int(DUR * SR)
    if y.shape[1] < n:
        y = np.pad(y, ((0, 0), (0, n - y.shape[1])))
    return y[:, :n].astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = {}
    for name, (path, family, semis) in CLIPS.items():
        y = load(path)
        np.save(OUT / f"{name}.npy", y)
        man[name] = {"src": str(path.relative_to(ROOT)), "family": family, "transpose": semis}
        print(name, y.shape, flush=True)
    base = np.load(OUT / "ru_orig.npy")
    for st in SHIFTS:
        y = np.stack([librosa.effects.pitch_shift(c, sr=SR, n_steps=st) for c in base]).astype(np.float32)
        name = f"ru_orig_ps{st:+d}"
        np.save(OUT / f"{name}.npy", y)
        man[name] = {"src": "librosa pitch_shift of ru_orig", "family": "ru_s1", "transpose": st}
        print(name, flush=True)
    # time shift by 2 latent frames (80 ms): tests the 5-frame pooling phase
    y = np.pad(base, ((0, 0), (3840, 0)))[:, : base.shape[1]]
    np.save(OUT / "ru_orig_tshift80ms.npy", y)
    man["ru_orig_tshift80ms"] = {"src": "ru_orig delayed 80 ms", "family": "ru_s1", "transpose": 0, "delay_s": 0.08}
    (ROOT / "exp_output/ace_direct/results/clips.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()

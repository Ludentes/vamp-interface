"""Stage 3 (.venv-music): what do ACE-Step 1.5's 5 Hz FSQ codes encode? Pitch, voice, words, timing.

Reads audio/codes/*.npz (encode_codes.py) and the sung-score MIDI of each guide family. Writes results/codes_probe.md
and results/codes_probe.json.

Measures, per clip pair aligned in time (all clips share the 69.1 s timeline):
  idx  = share of 5 Hz frames with the identical code (64,000-way);
  dig  = mean share of the 6 FSQ digits that agree (levels 8,8,8,5,5,5);
  cos  = mean cosine of the 2048-d hint vectors at 25 Hz (what the DiT sees);
on all frames and on sung frames (a score note sounds at the frame centre). Baselines: the same clip against itself
shifted by 5 s (timing destroyed, content kept) and against ACE plain takes (cs 0, ACE's own melody).
Pitch decoding: a logistic model from one-hot digits to the sung MIDI note, trained on some guides and tested on
others (leave one clip out), against a majority baseline; and the same model on pitch class.
"""
import json
import pathlib

import mido
import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = pathlib.Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
CODES = HERE / "audio" / "codes"
LEVELS = np.array([8, 8, 8, 5, 5, 5])
BASIS = np.cumprod([1, 8, 8, 8, 5, 5])
EO = ROOT / "exp_output"
MIDI = {
    "ru_s1": EO / "ace_ru_cover/guides/v3_ru_s1_orig_l8_score_sung.mid",
    "ru_t67": EO / "ace_ru_cover/guides/v3_ru_s1_t67_orig_l8_score_sung.mid",
    "en_e4": EO / "ace_en_cover/guides/v3_en_c1_full_score_sung.mid",
    "en_g4": EO / "ace_en_cover/guides/v3_en_c1f_t67_full_score_sung.mid",
    "en_alt": EO / "guide_pitch_p1/guides/v3b_en_r1f_base_score.mid",
}


def digits(idx):
    return (idx[:, None] // BASIS) % LEVELS


def notes(path):
    m = mido.MidiFile(str(path))
    t, on, out = 0.0, {}, []
    for msg in m:
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            on[msg.note] = t
        elif msg.type in ("note_off", "note_on") and msg.note in on:
            out.append((on.pop(msg.note), t, msg.note))
    return out


def frame_pitch(path, n, shift=0, rate=5.0):
    """MIDI note sounding at each code-frame centre (0 = none)."""
    p = np.zeros(n, int)
    centres = (np.arange(n) + 0.5) / rate
    for a, b, k in notes(path):
        p[(centres >= a) & (centres < b)] = k + shift
    return p


def load(name):
    z = np.load(CODES / f"{name}.npz")
    return {k: z[k] for k in z.files}


def cos_rows(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))


def compare(a, b, mask=None):
    n = min(len(a["idx_mean"]), len(b["idx_mean"]))
    ia, ib = a["idx_mean"][:n], b["idx_mean"][:n]
    m = np.ones(n, bool) if mask is None else mask[:n]
    da, db = digits(ia[m]), digits(ib[m])
    h = np.repeat(m, 5)[: min(len(a["hints_mean"]), len(b["hints_mean"]))]
    return {"idx": float(np.mean(ia[m] == ib[m])), "dig": float(np.mean(da == db)),
            "dig_each": [round(float(x), 3) for x in np.mean(da == db, 0)],
            "cos": cos_rows(a["hints_mean"][: len(h)][h], b["hints_mean"][: len(h)][h]),
            "lat_cos": cos_rows(a["lat_mean"][: len(h)][h], b["lat_mean"][: len(h)][h])}


def shifted(a, k=25):
    out = dict(a)
    out["idx_mean"] = np.roll(a["idx_mean"], k)
    out["hints_mean"] = np.roll(a["hints_mean"], 5 * k, 0)
    out["lat_mean"] = np.roll(a["lat_mean"], 5 * k, 0)
    return out


def main():
    have = {p.stem for p in CODES.glob("*.npz")}
    C = {n: load(n) for n in sorted(have)}
    res = {"stochastic_vae": {n: float(np.mean(c["idx_mean"] == c["idx_samp"])) for n, c in C.items()},
           "vae_std": {n: float(c["std_mean"]) for n, c in C.items()}}
    ref = C["ru_orig"]
    n = len(ref["idx_mean"])
    sung = frame_pitch(MIDI["ru_s1"], n) > 0
    pairs = [
        ("same notes, la instead of words", "ru_la"),
        ("same notes, flute", "ru_flute"),
        ("same notes, sine", "ru_sine"),
        ("+3 semitones, same voice (re-rendered)", "ru_t67"),
        ("pitch-shift -2", "ru_orig_ps-2"), ("pitch-shift -1", "ru_orig_ps-1"),
        ("pitch-shift +1", "ru_orig_ps+1"), ("pitch-shift +2", "ru_orig_ps+2"),
        ("delayed 80 ms", "ru_orig_tshift80ms"),
        *[(f"ACE K=0 take s{s} (ACE voice, our notes)", f"ru_take_k0_s{s}") for s in (1, 2, 3, 4)],
        *[(f"ACE take from sine guide s{s}", f"ru_take_sine_s{s}") for s in (1, 2)],
        *[(f"ACE plain take cs0 s{s} (own melody)", f"ru_take_cs0_s{s}") for s in (1, 2)],
    ]
    rows = []
    for label, other in pairs:
        if other not in C:
            continue
        rows.append({"label": label, "clip": other, "all": compare(ref, C[other]),
                     "sung": compare(ref, C[other], sung)})
    rows.append({"label": "itself shifted 5 s (timing destroyed)", "clip": "ru_orig<<5s",
                 "all": compare(ref, shifted(ref)), "sung": compare(ref, shifted(ref), sung)})
    # ACE take vs ACE take: how stable are codes across seeds of the same cover?
    for a, b in (("ru_take_k0_s1", "ru_take_k0_s2"), ("ru_take_cs0_s1", "ru_take_cs0_s2"),
                 ("ru_take_k0_s1", "ru_take_cs0_s1"), ("ru_sine", "ru_take_sine_s1")):
        if a in C and b in C:
            rows.append({"label": f"{a} vs {b}", "clip": f"{a}|{b}", "all": compare(C[a], C[b]),
                         "sung": compare(C[a], C[b], sung)})
    res["ru_pairs"] = rows
    # EN pairs
    en = []
    if "en_e4" in C:
        ne = len(C["en_e4"]["idx_mean"])
        sung_e = frame_pitch(MIDI["en_e4"], ne) > 0
        for label, a, b in (("EN E4 guide vs G4 guide (+3 st)", "en_e4", "en_g4"),
                            ("EN E4 guide vs K=1 take", "en_e4", "en_e4_take_k1_s2"),
                            ("EN E4 guide vs K=2 take s1", "en_e4", "en_e4_take_k2_s1"),
                            ("EN E4 guide vs K=2 take s2", "en_e4", "en_e4_take_k2_s2"),
                            ("EN E4 guide vs K=3 take", "en_e4", "en_e4_take_k3_s2"),
                            ("EN K=2 s1 vs K=2 s2", "en_e4_take_k2_s1", "en_e4_take_k2_s2")):
            if a in C and b in C:
                en.append({"label": label, "clip": f"{a}|{b}", "all": compare(C[a], C[b]),
                           "sung": compare(C[a], C[b], sung_e)})
    if "en_alt_base" in C:
        na = len(C["en_alt_base"]["idx_mean"])
        sung_a = frame_pitch(MIDI["en_alt"], na) > 0
        for label, b in (("EN alt flat line vs pexp 60", "en_alt_pexp60"),
                         ("EN alt flat line vs pexp 100 + vibrato", "en_alt_pexp100vib"),
                         ("EN alt pexp 60 mix vs its dry vocal alone", "en_alt_pexp60_vocal_dry")):
            a = "en_alt_base" if "vocal" not in b else "en_alt_pexp60"
            if b in C:
                en.append({"label": label, "clip": f"{a}|{b}", "all": compare(C[a], C[b]),
                           "sung": compare(C[a], C[b], sung_a)})
    res["en_pairs"] = en

    # pitch decoding from codes: leave-one-clip-out over guides with known notes
    sets = [("ru_orig", "ru_s1", 0), ("ru_t67", "ru_t67", 0), ("en_e4", "en_e4", 0), ("en_g4", "en_g4", 0),
            ("en_alt_base", "en_alt", 0), ("ru_orig_ps-2", "ru_s1", -2), ("ru_orig_ps+2", "ru_s1", 2),
            ("ru_flute", "ru_s1", 0), ("ru_sine", "ru_s1", 0)]
    X, Y, G = [], [], []
    for clip, fam, sh in sets:
        if clip not in C:
            continue
        idx = C[clip]["idx_mean"]
        p = frame_pitch(MIDI[fam], len(idx), sh)
        m = p > 0
        d = digits(idx[m])
        oh = np.concatenate([np.eye(L)[d[:, i]] for i, L in enumerate(LEVELS)], 1)
        X.append(oh)
        Y.append(p[m])
        G += [clip] * int(m.sum())
    dec = {}
    if X:
        X, Y, G = np.concatenate(X), np.concatenate(Y), np.array(G)
        for target, y in (("midi", Y), ("pitch_class", Y % 12)):
            acc, base, within1 = [], [], []
            for g in sorted(set(G)):
                tr, te = G != g, G == g
                if len(set(y[tr])) < 2:
                    continue
                clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
                pr = clf.predict(X[te])
                acc.append(float(np.mean(pr == y[te])))
                vals, cnt = np.unique(y[tr], return_counts=True)
                base.append(float(np.mean(y[te] == vals[cnt.argmax()])))
                if target == "midi":
                    within1.append(float(np.mean(np.abs(pr - y[te]) <= 1)))
            dec[target] = {"loo_acc_mean": float(np.mean(acc)), "majority_baseline": float(np.mean(base)),
                           "per_clip": dict(zip(sorted(set(G)), [round(a, 3) for a in acc]))}
            if within1:
                dec[target]["within_1_semitone"] = float(np.mean(within1))
        # in-sample ceiling: how many distinct pitches share one code?
        idx_all = np.concatenate([C[c]["idx_mean"][frame_pitch(MIDI[f], len(C[c]["idx_mean"]), s) > 0]
                                  for c, f, s in sets if c in C])
        dec["frames"] = int(len(Y))
        dec["distinct_codes_on_sung_frames"] = int(len(set(idx_all.tolist())))
        # which digits carry pitch: decode MIDI from subsets of digits; normalised mutual information per digit
        from sklearn.metrics import normalized_mutual_info_score as nmi
        D = np.concatenate([digits(C[c]["idx_mean"][frame_pitch(MIDI[f], len(C[c]["idx_mean"]), s) > 0])
                            for c, f, s in sets if c in C])
        dec["nmi_digit_vs_midi"] = [round(float(nmi(Y, D[:, i])), 3) for i in range(6)]
        cols = np.cumsum([0] + list(LEVELS))
        for tag, keep in (("digits_0_2", (0, 2)), ("digits_1_3_4_5", (1, 3, 4, 5))):
            sel = np.concatenate([np.arange(cols[i], cols[i + 1]) for i in keep])
            acc = []
            for g in sorted(set(G)):
                tr, te = G != g, G == g
                clf = LogisticRegression(max_iter=2000).fit(X[tr][:, sel], Y[tr])
                acc.append(float(np.mean(clf.predict(X[te][:, sel]) == Y[te])))
            dec[f"midi_loo_acc_{tag}"] = float(np.mean(acc))
        # train on all guides, test on ACE's K=0 takes (ACE voice; labels = our score, which ACE follows ~0.6-0.75)
        clf = LogisticRegression(max_iter=2000).fit(X, Y)
        ace = {}
        for c in sorted(k for k in C if k.startswith("ru_take_k0") or k.startswith("en_e4_take")):
            fam = "ru_s1" if c.startswith("ru") else "en_e4"
            p = frame_pitch(MIDI[fam], len(C[c]["idx_mean"]))
            m = p > 0
            d = digits(C[c]["idx_mean"][m])
            oh = np.concatenate([np.eye(L)[d[:, i]] for i, L in enumerate(LEVELS)], 1)
            pr = clf.predict(oh)
            ace[c] = {"exact": round(float(np.mean(pr == p[m])), 3),
                      "within_1": round(float(np.mean(np.abs(pr - p[m]) <= 1)), 3),
                      "octave_off": round(float(np.mean(np.abs(pr - p[m]) >= 11)), 3)}
        dec["guides_to_ace_takes"] = ace
        # digit value vs MIDI note: mean of digits 0 and 2 per note (guides)
        dec["digit02_mean_by_midi"] = {int(k): [round(float(D[Y == k, 0].mean()), 2), round(float(D[Y == k, 2].mean()), 2),
                                                int((Y == k).sum())] for k in sorted(set(Y.tolist())) if (Y == k).sum() >= 10}
    res["pitch_decoding"] = dec
    (HERE / "results" / "codes_probe.json").write_text(json.dumps(res, indent=1))

    lines = ["# Code probe: what ACE-Step 1.5's 5 Hz FSQ codes carry", "",
             "Generated by `scripts/analyse_codes.py`. Reference clip: RU s1 8-line guide (Awata, E4). Columns: exact",
             "code match, FSQ digit agreement, cosine of the 25 Hz hint vectors the DiT sees, cosine of the VAE latents;",
             "all frames / sung frames.", "",
             "| pair | code match all | code match sung | digits sung | hint cos sung | latent cos sung |",
             "|---|---|---|---|---|---|"]
    for r in rows + en:
        lines.append(f"| {r['label']} | {r['all']['idx']:.3f} | {r['sung']['idx']:.3f} | {r['sung']['dig']:.3f} | "
                     f"{r['sung']['cos']:.3f} | {r['sung']['lat_cos']:.3f} |")
    lines += ["", "Digit agreement per FSQ digit (sung frames), same order:", ""]
    for r in rows + en:
        lines.append(f"- {r['label']}: {r['sung']['dig_each']}")
    lines += ["", "## Pitch decoding (leave one clip out, logistic on one-hot digits)", "",
              "```", json.dumps(dec, indent=1), "```", "",
              "## VAE sampling noise", "",
              "Share of codes unchanged when the latent is a posterior sample (as ComfyUI's VAEEncode does) instead of the mean:",
              "", "```", json.dumps(res["stochastic_vae"], indent=0), "```"]
    (HERE / "results" / "codes_probe.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

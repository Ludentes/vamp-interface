"""Symbolic spike, step 5-6: checks (a)-(d) and the preview mix.

  uv run --no-project --with librosa --with numpy --with soundfile python measure.py SPIKE_DIR

Reads SPIKE_DIR/project/{verse_score.json,shared_tempo.json,openutau/*.json} and SPIKE_DIR/audio/*.wav.
Writes SPIKE_DIR/project/measure.json and SPIKE_DIR/audio/preview_mix.wav.
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

VOWELS = {"a", "A", "e", "E", "i", "o", "u", "y", "Y", "I", "O", "U"}
SR = 44100
HOP = 256


def stats(err_ms):
    e = np.asarray([x for x in err_ms if x is not None], float)
    if len(e) == 0:
        return {"n": 0}
    return {"n": int(len(e)), "median_abs_ms": round(float(np.median(np.abs(e))), 1),
            "p95_abs_ms": round(float(np.percentile(np.abs(e), 95)), 1),
            "max_abs_ms": round(float(np.max(np.abs(e))), 1),
            "median_signed_ms": round(float(np.median(e)), 1)}


def check_lyrics(score, ph):
    """(a): word reconstruction on import + vowel-per-note placement after phonemizing."""
    notes = ph["notes"]
    words = {}
    for i, n in enumerate(score["notes"]):
        words.setdefault(n["word"], []).append(i)
    import_mism, place_mism, count_mism, rows = [], [], [], []
    for w, idx in words.items():
        want = "".join(score["notes"][i]["syllable"] for i in idx)
        got = [notes[i]["Lyric"] for i in idx]
        if got[0] != want or any(g != "+" for g in got[1:]):
            import_mism.append({"word": w, "want": want, "got": got})
        phs = notes[idx[0]]["phonemes"]
        vow = [p for p in phs if p["Phoneme"].split("/")[-1] in VOWELS]
        if len(vow) != len(idx):
            count_mism.append({"word": want, "notes": len(idx), "vowels": [p["Phoneme"] for p in vow]})
        for j, i in enumerate(idx):
            n = notes[i]
            v = vow[j] if j < len(vow) else None
            ok = v is not None and n["note_ms"] - 30 <= v["PositionMs"] < n["note_end_ms"]
            rows.append({"i": i, "syllable": score["notes"][i]["syllable"], "lyric": n["Lyric"],
                         "vowel": v and v["Phoneme"], "vowel_ms": v and round(v["PositionMs"], 1),
                         "note_ms": round(n["note_ms"], 1), "ok": bool(ok)})
            if not ok:
                place_mism.append(rows[-1])
    return {"notes": len(score["notes"]), "words": len(words),
            "import_word_mismatches": import_mism, "vowel_count_mismatches": count_mism,
            "syllable_note_mismatches": len(place_mism), "mismatch_rows": place_mism,
            "phonemes_by_word": [{"word": "".join(score["notes"][i]["syllable"] for i in idx),
                                  "phonemes": " ".join(p["Phoneme"].split("/")[-1] for p in notes[idx[0]]["phonemes"])}
                                 for idx in words.values()],
            "rows": rows}


def f0_midi(y):
    f0, vflag, _ = librosa.pyin(y, fmin=130, fmax=1100, sr=SR, hop_length=HOP, frame_length=2048)
    t = librosa.times_like(f0, sr=SR, hop_length=HOP)
    m = librosa.hz_to_midi(f0)
    m[~vflag] = np.nan
    return t, m


def pitch_onsets(t, m, exp):
    """Detected onset per note: where f0 crosses the midpoint from the previous note's pitch (pitch change), or
    the first voiced frame within 1 st of the target (phrase start after a rest). None for repeated pitches."""
    out = []
    for i, e in enumerate(exp):
        lo, hi = e["sec"] - 0.25, e["sec"] + 0.25
        sel = (t >= lo) & (t <= hi)
        tt, mm = t[sel], m[sel]
        prev = exp[i - 1] if i else None
        gap = prev is None or e["sec"] - prev["end_sec"] > 0.05
        if gap:
            k = np.where(np.abs(mm - e["pitch"]) <= 1.0)[0]
            out.append(float(tt[k[0]]) if len(k) else None)
            continue
        if prev["pitch"] == e["pitch"]:
            out.append(None)
            continue
        mid = (prev["pitch"] + e["pitch"]) / 2.0
        s = np.sign(e["pitch"] - prev["pitch"])
        k = np.where(s * (mm - mid) >= 0)[0]
        out.append(float(tt[k[0]]) if len(k) else None)
    return out


def nearest(det, targets, win):
    det = np.asarray(det)
    res = []
    for x in targets:
        if x is None or len(det) == 0:
            res.append(None)
            continue
        j = int(np.argmin(np.abs(det - x)))
        res.append(float(det[j]) if abs(det[j] - x) <= win else None)
    return res


def main(root: Path) -> int:
    proj, audio = root / "project", root / "audio"
    score = json.loads((proj / "verse_score.json").read_text())
    st = json.loads((proj / "shared_tempo.json").read_text())
    exp = st["vocal_expected"]
    res = {}

    # (a) lyrics: the main render (MusicXML lyrics + shared map) and the MIDI route
    for name in ("vocal_xml_shared", "vocal_midi_shared", "vocal_xml_flat"):
        ph = json.loads((proj / "openutau" / f"{name}.phonemes.json").read_text())
        res[f"a_{name}"] = check_lyrics(score, ph)

    # (b) tempo honoured, deterministic: OpenUtau's own note times vs the intended map
    def ou_note_err(name, key):
        ph = json.loads((proj / "openutau" / f"{name}.phonemes.json").read_text())
        return stats([(n["note_ms"] / 1000 - e[key]) * 1000 for n, e in zip(ph["notes"], exp)])
    res["b_project_note_times_vs_shared_map"] = {
        "xml_shared (MusicXML lyrics + tempo from shared MIDI)": ou_note_err("vocal_xml_shared", "sec"),
        "midi_shared (MIDI import)": ou_note_err("vocal_midi_shared", "sec"),
        "xml_bartempo (MusicXML, one <sound tempo> per bar)": ou_note_err("vocal_xml_bartempo", "sec"),
        "xml_flat (MusicXML, 66 bpm)": ou_note_err("vocal_xml_flat", "sec"),
    }

    # audio onsets
    yp, _ = librosa.load(audio / "piano.wav", sr=SR, mono=True)
    p_det = librosa.onset.onset_detect(y=yp, sr=SR, hop_length=HOP, units="time", backtrack=False)
    p_exp = st["piano_expected"]
    p_hit = nearest(p_det, p_exp, 0.1)
    res["c_piano_onsets_vs_map"] = stats([(h - x) * 1000 if h is not None else None for h, x in zip(p_hit, p_exp)])
    res["c_piano_onsets_vs_map"]["expected"] = len(p_exp)

    renders = {}
    for name in ("vocal_xml_shared", "vocal_xml_flat", "vocal_xml_bartempo"):
        y, _ = librosa.load(audio / f"{name}.wav", sr=SR, mono=True)
        t, m = f0_midi(y)
        renders[name] = (y, t, m, pitch_onsets(t, m, exp))
    y, t, m, v_on = renders["vocal_xml_shared"]
    res["c_vocal_pitch_onsets_vs_shared_map"] = stats(
        [(d - e["sec"]) * 1000 if d is not None else None for d, e in zip(v_on, exp)])
    res["b_vocal_audio_fit"] = {}
    for name, (_, _, _, on) in renders.items():
        res["b_vocal_audio_fit"][name] = {
            "vs_shared_rubato_map": stats([(d - e["sec"]) * 1000 if d is not None else None for d, e in zip(on, exp)]),
            "vs_flat_66": stats([(d - e["flat_sec"]) * 1000 if d is not None else None for d, e in zip(on, exp)]),
        }
    v_flux = librosa.onset.onset_detect(y=y, sr=SR, hop_length=HOP, units="time", backtrack=False)
    v_hit = nearest(v_flux, [e["sec"] for e in exp], 0.15)
    res["c_vocal_flux_onsets_vs_shared_map"] = stats(
        [(h - e["sec"]) * 1000 if h is not None else None for h, e in zip(v_hit, exp)])

    # piano vs vocal on shared beats (every vocal onset is on the piano's eighth grid)
    pq = st["piano_score_onsets_q"]
    pmap = {round(q, 3): h for q, h in zip(pq, p_hit)}
    pv = []
    for d, e in zip(v_on, exp):
        h = pmap.get(round(e["onset_q"], 3))
        pv.append((d - h) * 1000 if d is not None and h is not None else None)
    res["c_vocal_minus_piano_detected"] = stats(pv)
    pv2 = []
    for h_v, e in zip(v_hit, exp):
        h = pmap.get(round(e["onset_q"], 3))
        pv2.append((h_v - h) * 1000 if h_v is not None and h is not None else None)
    res["c_vocal_flux_minus_piano_detected"] = stats(pv2)
    # piano onset detector/sample latency is a constant; remove it and look at the residual
    lat = res["c_piano_onsets_vs_map"]["median_signed_ms"]
    res["c_vocal_flux_minus_piano_latency_corrected"] = stats([x + lat if x is not None else None for x in pv2])
    res["c_vocal_pitch_minus_piano_latency_corrected"] = stats([x + lat if x is not None else None for x in pv])
    yf = renders["vocal_xml_flat"][0]
    f_hit = nearest(librosa.onset.onset_detect(y=yf, sr=SR, hop_length=HOP, units="time"), [e["flat_sec"] for e in exp], 0.15)
    res["calib_vocal_flux_flat_render_vs_flat_map"] = stats(
        [(h - e["flat_sec"]) * 1000 if h is not None else None for h, e in zip(f_hit, exp)])

    # (d) tuning route: f0 on the probe note (index 9) with tuning=+50 vs without
    _, _, _, _ = renders["vocal_xml_shared"]
    yt, _ = librosa.load(audio / "vocal_xml_shared_tuning50.wav", sr=SR, mono=True)
    tt, mt_ = f0_midi(yt)
    e9 = exp[9]
    a, b = e9["sec"] + 0.25 * (e9["end_sec"] - e9["sec"]), e9["end_sec"] - 0.25 * (e9["end_sec"] - e9["sec"])
    def med_cents(tv, mv):
        s = (tv >= a) & (tv <= b)
        return round(float(np.nanmedian(mv[s]) - e9["pitch"]) * 100, 1)
    alter = json.loads((proj / "openutau" / "alter_probe.import.json").read_text())["parts"][0]["notes"][9]
    res["d_alter_0_5"] = {"musicxml": "G4 with <alter>0.5</alter> (want +50 cents)",
                          "imported_tone": alter["tone"], "imported_tuning": alter["tuning"],
                          "verdict": "truncated: (int)0.5 = 0, no warning" if alter["tone"] == 67 and alter["tuning"] == 0 else "kept/rounded",
                          "tuning_route_f0_cents_vs_G4": {"tuning_0": med_cents(t, m), "tuning_50": med_cents(tt, mt_)}}

    # preview mix: vocal as rendered, piano scaled to sit 6 dB under the vocal (RMS), sum, peak-normalise -1 dBFS
    yv = renders["vocal_xml_shared"][0]
    n = max(len(yv), len(yp))
    yv2, yp2 = np.pad(yv, (0, n - len(yv))), np.pad(yp, (0, n - len(yp)))
    rms = lambda z: np.sqrt(np.mean(z[np.abs(z) > 1e-4] ** 2))
    g = rms(yv2) / rms(yp2) * 10 ** (-6 / 20)
    mix = yv2 + g * yp2
    mix = mix / np.max(np.abs(mix)) * 10 ** (-1 / 20)
    sf.write(audio / "preview_mix.wav", mix, SR)
    res["mix"] = {"piano_gain_db": round(20 * np.log10(g), 1), "seconds": round(n / SR, 2)}

    (proj / "measure.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    short = {k: v for k, v in res.items() if not k.startswith("a_")}
    for k in ("a_vocal_xml_shared", "a_vocal_midi_shared"):
        short[k] = {x: res[k][x] for x in ("notes", "words", "import_word_mismatches", "vowel_count_mismatches",
                                         "syllable_note_mismatches")}
    print(json.dumps(short, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))

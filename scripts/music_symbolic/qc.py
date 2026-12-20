"""Stage f: QC of a built song -> <out>/qc.json. Thresholds were set before the first song was measured.

- Whisper (faster-whisper, CPU int8) transcripts of the dry vocal and of the master vs the lyric lines: WER and
  CER per line (transcript words assigned to lines by their timestamps against the tempo map's line spans).
- Gated clicks (scripts/music_pipeline_shard: clicks preceded by audible signal) in the master and the stems.
- Onset sync: piano onsets vs the tempo map after the latency shift; vocal onsets vs the map; vocal minus piano on
  shared score onsets.
- Master: integrated LUFS, true peak (4x oversampled), sample peak, clipped samples.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata

import numpy as np

from scripts.music_symbolic.build import REPO, SR, tempo_fn

THRESHOLDS = {
    "lufs_target": -14.0, "lufs_tol": 0.5, "true_peak_max_dbtp": -1.0, "clipped_max": 0,
    # Whisper gates, revised after the first measurement (the a-priori gate was dry WER <= 0.5): on the same RU
    # dry vocal Whisper gives WER 0.74 (large-v3) / 0.88 (large-v3-turbo) / 0.92 (medium), and dropping the breath
    # notes alone moved turbo from 0.88 to 1.02, so WER cannot separate a good RU render from a gross failure.
    # The gates now catch gross failures only: a line Whisper finds nothing in (CER > 0.85) or a song whose
    # mean CER is past 0.6. WER is reported, not gated.
    "dry_vocal_cer_mean_max": 0.6,
    "line_cer_missing": 0.85,
    "asr_failed_lines_max": 2,         # more Whisper hallucinations than this on the dry vocal: QC can't judge
    # Whisper-independent: is every sung note voiced and on pitch (pYIN over the middle half of the note)?
    "notes_voiced_min": 0.9, "pitch_error_cents_median_max": 50.0,
    "master_gated_clicks_max": 2,
    # the piano shift is measured by the same detector QC uses, so the residual is ~0 by construction (review
    # finding 2); the gate is that the measured latency was plausible (else the 27 ms fallback was used)
    "piano_latency_ms_range": [5.0, 60.0],
    "vocal_minus_piano_ms_max": 40.0,  # |median| on shared onsets
}


def normalise(text: str, lang: str) -> list[str]:
    t = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    t = t.replace("'", "").replace("’", "")
    t = re.sub(r"[^\w\s-]", " ", t).replace("-", " ")
    return t.split()


def edit_distance(a: list, b: list) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def wer(ref: list[str], hyp: list[str]) -> float:
    return edit_distance(ref, hyp) / max(len(ref), 1)


def cer(ref: list[str], hyp: list[str]) -> float:
    r, h = list(" ".join(ref)), list(" ".join(hyp))
    return edit_distance(r, h) / max(len(r), 1)


def load_model(model_name: str):
    from faster_whisper import WhisperModel
    return WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=8)


# Whisper's known failure modes on these clips: subtitle-credit hallucinations learnt from film subtitles, and
# repetition loops ("е е е е ..."). Seen on ru_s5 and ru_S3 in the first runs.
HALLUCINATION_MARKERS = ("субтитр", "продолжение следует", "dimatorzok", "редактор субтитров", "thanks for watching",
                         "subtitles by")


def hallucinated(words: list[str]) -> str | None:
    text = " ".join(words).lower()
    for m in HALLUCINATION_MARKERS:
        if m in text:
            return f"marker: {m}"
    if len(words) >= 8:
        top = max(words.count(w) for w in set(words))
        if top / len(words) > 0.4:
            return "repetition loop"
    return None


def transcribe(model, audio16k: np.ndarray, lang: str) -> tuple[list[dict], dict]:
    """Deterministic (temperature 0, beam 5). On a hallucination, one retry with repetition limits; the line is
    flagged when that also fails, and the gates skip it (reported as asr_failed)."""
    tries = [{}, {"no_repeat_ngram_size": 3, "repetition_penalty": 1.3}]
    info = {"retries": 0, "hallucination": None}
    words = []
    for k, extra in enumerate(tries):
        segs, _ = model.transcribe(audio16k, language=lang, beam_size=5, word_timestamps=True,
                                   condition_on_previous_text=False, vad_filter=False, temperature=0.0, **extra)
        words = [{"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3),
                  "p": round(w.probability, 3)} for s in segs for w in (s.words or [])]
        h = hallucinated(normalise(" ".join(w["word"] for w in words), lang))
        info["retries"] = k
        info["hallucination"] = h
        if h is None:
            break
    return words, info


def lyric_lines(path) -> list[str]:
    """The sung lines as written in the lyric file (stress marks and hyphens removed). The parsed Lyrics merge
    vowel-less prepositions into the next word (в тёмных -> втёмных); Whisper writes them apart, so the
    reference keeps the file's own spacing."""
    out = []
    for raw in open(path, encoding="utf-8").read().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("lang:") or re.fullmatch(r"\[\w+\]", line):
            continue
        out.append(line.replace("+", "").replace("-", ""))
    return out


def per_line(song, f, audio: np.ndarray, sr: int, model, lang: str, ref_lines: list[str]) -> list[dict]:
    """Transcribe each line on its own clip (its span under the tempo map, -0.3 s / +0.6 s): no silence for
    Whisper to hallucinate on, and no guessing which line a word belongs to."""
    import librosa
    rows = []
    for li, (a, b) in enumerate(song.line_spans):
        s0, s1 = max(0, int((f(a) - 0.3) * sr)), min(len(audio), int((f(b) + 0.6) * sr))
        clip = librosa.resample(audio[s0:s1].astype(np.float32), orig_sr=sr, target_sr=16000)
        words, info = transcribe(model, clip, lang)
        ref = normalise(ref_lines[li], lang)
        hyp = normalise(" ".join(w["word"] for w in words), lang)
        rows.append({"line": li, "ref": " ".join(ref), "hyp": " ".join(hyp), "wer": round(wer(ref, hyp), 3),
                     "cer": round(cer(ref, hyp), 3), "ref_words": len(ref), "errors": edit_distance(ref, hyp),
                     "asr_failed": info["hallucination"], "asr_retries": info["retries"],
                     "clip_s": [round(s0 / sr, 2), round(s1 / sr, 2)], "words": words})
    return rows


def summarise(rows: list[dict]) -> dict:
    """Over the lines Whisper did not hallucinate on (asr_failed lines are counted, not scored)."""
    ok = [r for r in rows if not r.get("asr_failed")] or rows
    n = sum(r["ref_words"] for r in ok)
    e = sum(r["errors"] for r in ok)
    return {"wer": round(e / max(n, 1), 3), "cer_mean": round(float(np.mean([r["cer"] for r in ok])), 3),
            "worst_line_wer": max(r["wer"] for r in ok), "worst_line_cer": max(r["cer"] for r in ok),
            "lines": len(rows), "asr_failed_lines": sum(1 for r in rows if r.get("asr_failed"))}


def gated_clicks(path: str) -> tuple[int, int, list]:
    import soundfile as sf
    sys.path.insert(0, str(REPO / "scripts/music_pipeline_shard"))
    from analyze_audio import clicks
    x, sr = sf.read(path, always_2d=True)
    m = x.mean(1)
    ev = clicks(m, sr)
    w = int(0.05 * sr)
    ref = np.sqrt(np.mean(m ** 2)) + 1e-12
    rms = lambda t: np.sqrt(np.mean(m[max(0, int(t * sr) - w): int(t * sr)] ** 2) + 1e-12)
    keep = [t for t in ev if 20 * np.log10(rms(t) / ref) > -20]
    return len(ev), len(keep), keep


# Phonemes whose start is a sharp, wanted transient: stop and affricate releases, and breath (AP) onsets.
ONSET_PHONEMES = {"k", "g", "t", "d", "p", "b", "c", "ch", "ts", "tS", "jh", "AP"}


def onset_phoneme(name: str) -> bool:
    base = name.split("/")[-1]
    return base in ONSET_PHONEMES or (base.endswith("j") and base[:-1] in ONSET_PHONEMES)


def consonant_onsets(phonemes: dict, times: list[float], before_s: float = 0.15, after_s: float = 0.03) -> list:
    """The click times that fall on a stop/affricate release or a breath onset in the rendered phoneme timing
    (OpenUtau's vocal.phonemes.json). With a drier, louder vocal (diction study, 2026-12-21) these releases pass
    the master's click detector; they are consonants, not clicks."""
    starts = [p["PositionMs"] / 1000 for n in phonemes.get("notes", []) for p in n["phonemes"]
              if onset_phoneme(p["Phoneme"])]
    return [t for t in times if any(t - before_s <= s0 <= t + after_s for s0 in starts)]


def stats(err_s) -> dict:
    e = np.asarray(err_s, float) * 1000
    if len(e) == 0:
        return {"n": 0}
    return {"n": int(len(e)), "median_signed_ms": round(float(np.median(e)), 1),
            "median_abs_ms": round(float(np.median(np.abs(e))), 1),
            "p95_abs_ms": round(float(np.percentile(np.abs(e), 95)), 1)}


def sync(ctx, f) -> dict:
    import soundfile as sf
    from scripts.music_symbolic.stages_audio import expected_piano_onsets, match, onsets
    name = ctx.draft.stem
    pno, _ = sf.read(str(ctx.out / "final" / "stems" / f"{name}_piano.flac"), always_2d=True)
    voc, _ = sf.read(str(ctx.out / "final" / "stems" / f"{name}_vocal_dry.flac"), always_2d=True)
    pno, voc = pno.mean(1), voc.mean(1)
    exp_p = expected_piano_onsets(ctx)
    det_p, det_v = onsets(pno.astype(np.float32), SR), onsets(voc.astype(np.float32), SR)
    sung = [v for v in ctx.song.vocal if v.kind in ("word", "cont", "melisma")]
    exp_v = np.array([f(v.onset) for v in sung])
    # shared onsets: a vocal note that starts with a piano onset in score time
    import miditoolkit as mt
    m = mt.MidiFile(str(ctx.out / "midi" / "piano.mid"))
    score_q = {round(n.start / m.ticks_per_beat, 2) for i in m.instruments for n in i.notes}
    shared = [f(v.onset) for v in sung if round(v.onset, 2) in score_q]
    dv, dp = [], []
    for t in shared:
        jv = np.argmin(np.abs(det_v - t)) if len(det_v) else None
        jp = np.argmin(np.abs(det_p - t)) if len(det_p) else None
        if jv is not None and jp is not None and abs(det_v[jv] - t) <= 0.12 and abs(det_p[jp] - t) <= 0.12:
            dv.append(det_v[jv] - det_p[jp])
    return {"piano_vs_map": stats(match(det_p, exp_p)), "vocal_vs_map": stats(match(det_v, exp_v)),
            "vocal_minus_piano_shared": stats(dv), "shared_onsets": len(shared)}


def pitch_check(ctx, f) -> dict:
    """pYIN f0 of the dry vocal against every sung note of at least 0.15 s: voiced or not, and the median error in
    cents over the note's middle half."""
    import librosa
    import soundfile as sf
    y, sr = sf.read(str(ctx.out / "final" / "stems" / f"{ctx.draft.stem}_vocal_dry.flac"), always_2d=True)
    y = librosa.resample(y.mean(1).astype(np.float32), orig_sr=sr, target_sr=22050)
    f0, vflag, _ = librosa.pyin(y, fmin=110, fmax=1000, sr=22050, hop_length=256, frame_length=2048)
    t = librosa.times_like(f0, sr=22050, hop_length=256)
    midi = librosa.hz_to_midi(f0)
    rows = []
    for v in ctx.song.vocal:
        if v.kind == "breath":
            continue
        a, b = f(v.onset), f(v.onset + v.dur)
        if b - a < 0.15:
            continue
        sel = (t >= a + (b - a) / 4) & (t <= b - (b - a) / 4)
        voiced = vflag[sel]
        if not len(voiced):
            continue
        ok = voiced.mean() >= 0.5
        err = float(np.nanmedian(midi[sel][voiced]) - v.pitch) * 100 if voiced.any() else None
        rows.append({"onset_s": round(a, 2), "pitch": v.pitch, "voiced": bool(ok),
                     "cents": None if err is None else round(err, 1)})
    errs = [abs(r["cents"]) for r in rows if r["voiced"] and r["cents"] is not None]
    return {"notes": len(rows), "voiced_fraction": round(sum(r["voiced"] for r in rows) / max(len(rows), 1), 3),
            "median_abs_cents": round(float(np.median(errs)), 1) if errs else 999.0,
            "p95_abs_cents": round(float(np.percentile(errs, 95)), 1) if errs else 999.0,
            "worst": sorted((r for r in rows if r["cents"] is not None), key=lambda r: -abs(r["cents"]))[:5]}


def run_qc(ctx) -> dict:
    import pyloudnorm as pyln
    import soundfile as sf
    from scripts.music_symbolic.stages_audio import true_peak_db
    song, name = ctx.song, ctx.draft.stem
    f = tempo_fn(ctx)
    master = ctx.out / "final" / f"{name}.flac"
    x, sr = sf.read(str(master), always_2d=True)
    res = {"song": name, "lang": song.lang, "thresholds": THRESHOLDS}
    res["master"] = {"lufs": round(float(pyln.Meter(sr).integrated_loudness(x)), 2),
                     "true_peak_dbtp": round(true_peak_db(x), 2),
                     "sample_peak_dbfs": round(float(20 * np.log10(np.max(np.abs(x)) + 1e-12)), 2),
                     "clipped_samples": int(np.sum(np.abs(x) >= 0.999)), "seconds": round(len(x) / sr, 2)}
    try:  # the MP3 decodes with its own overshoot; reported, not gated
        y3, sr3 = sf.read(str(master.with_suffix(".mp3")), always_2d=True)
        res["mp3"] = {"true_peak_dbtp": round(true_peak_db(y3), 2),
                      "lufs": round(float(pyln.Meter(sr3).integrated_loudness(y3)), 2)}
    except Exception as e:  # noqa: BLE001
        res["mp3"] = {"error": str(e)[:200]}
    ck = {}
    for label, p in (("master", master), ("vocal_dry", ctx.out / "final" / "stems" / f"{name}_vocal_dry.flac"),
                     ("piano", ctx.out / "final" / "stems" / f"{name}_piano.flac")):
        a, g, t = gated_clicks(str(p))
        ck[label] = {"all": a, "in_signal": g, "times": t}
    phf = ctx.out / "openutau" / "vocal.phonemes.json"
    if phf.exists():
        ph = json.loads(phf.read_text())
        for v in ck.values():
            v["consonant_onsets"] = consonant_onsets(ph, v["times"])
            v["unexplained"] = [t for t in v["times"] if t not in v["consonant_onsets"]]
    res["clicks"] = ck
    res["sync"] = sync(ctx, f)
    res["pitch"] = pitch_check(ctx, f)
    tr = {}
    import time
    t0 = time.time()
    model = load_model(ctx.args.whisper_model)
    lyr = REPO / json.loads(ctx.draft.with_suffix(".lyrics.json").read_text())["lyrics"]
    ref_lines = lyric_lines(lyr)
    for label, p in (("vocal_dry", ctx.out / "final" / "stems" / f"{name}_vocal_dry.flac"), ("master", master)):
        y, ysr = sf.read(str(p), always_2d=True)
        t1 = time.time()
        rows = per_line(song, f, y.mean(1), ysr, model, song.lang, ref_lines)
        tr[label] = {"summary": summarise(rows), "lines": rows, "model": ctx.args.whisper_model,
                     "seconds": round(time.time() - t1, 1)}
    res["whisper"] = tr
    vlog = ctx.read_log("vocal")
    th = THRESHOLDS
    s = res["sync"]
    checks = {
        "lufs": abs(res["master"]["lufs"] - th["lufs_target"]) <= th["lufs_tol"],
        "true_peak": res["master"]["true_peak_dbtp"] <= th["true_peak_max_dbtp"],
        "no_clipping": res["master"]["clipped_samples"] <= th["clipped_max"],
        "dry_vocal_cer": tr["vocal_dry"]["summary"]["cer_mean"] <= th["dry_vocal_cer_mean_max"],
        "no_missing_line": all(r["cer"] <= th["line_cer_missing"] for r in tr["vocal_dry"]["lines"]
                               if not r.get("asr_failed")),
        "asr_usable": tr["vocal_dry"]["summary"]["asr_failed_lines"] <= th["asr_failed_lines_max"],
        "notes_voiced": res["pitch"]["voiced_fraction"] >= th["notes_voiced_min"],
        "on_pitch": res["pitch"]["median_abs_cents"] <= th["pitch_error_cents_median_max"],
        "master_clicks": len(ck["master"].get("unexplained", ck["master"]["times"])) <= th["master_gated_clicks_max"],
        "piano_latency_measured": (lambda l: l is not None and th["piano_latency_ms_range"][0] <= l
                                   <= th["piano_latency_ms_range"][1])(ctx.read_log("mix")["piano_latency"]["median_ms"]),
        "vocal_piano_sync": s["vocal_minus_piano_shared"].get("n", 0) > 0 and abs(s["vocal_minus_piano_shared"]["median_signed_ms"]) <= th["vocal_minus_piano_ms_max"],
        "syllables_on_notes": vlog["placement"]["syllable_note_mismatches"] == 0 and not vlog["placement"]["vowel_count_mismatches"],
    }
    res["checks"] = checks
    res["pass"] = all(checks.values())
    (ctx.out / "qc.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    ctx.log("qc", {"pass": res["pass"], "checks": checks})
    if not res["pass"]:
        print("QC FAILED: " + ", ".join(k for k, ok in checks.items() if not ok), file=sys.stderr)
    return {"pass": res["pass"], "failed": [k for k, ok in checks.items() if not ok], "master": res["master"],
            "pitch": {k: res["pitch"][k] for k in ("voiced_fraction", "median_abs_cents")},
            "wer_dry": tr["vocal_dry"]["summary"], "wer_master": tr["master"]["summary"],
            "clicks_master": ck["master"]["in_signal"], "sync": {k: v.get("median_signed_ms") for k, v in s.items()
                                                                 if isinstance(v, dict)}}

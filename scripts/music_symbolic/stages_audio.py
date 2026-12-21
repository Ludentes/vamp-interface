"""Stages c-f of the symbolic build: vocal (OpenUtau + CHiAKi), piano (sfizz + Salamander), mix + master, QC."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from scripts.music_symbolic.mixmath import balance_gain_db, db_to_gain
from scripts.music_symbolic.build import (CHIAKI, OU_DLL, PHONEMIZER, REPO, SALAMANDER, SFIZZ, SR, Ctx, child_env,
                                          run, tempo_fn)

OU_SRC = Path("/home/newub/w/openutau/src")
PIANO_LATENCY_DEFAULT_MS = 27.0   # spike: constant Salamander attack + detector latency
TAIL_S, FADE_S = 4.0, 2.5         # after the last bar: let the final chord ring, then fade
VOCAL_OVER_PIANO_LU = 8.0          # diction study 2026-12-21 (was 6.0)
VOCAL_OVER_DRUMS_LU = 6.0          # electro_swing texture: the drum stem 6 dB under the vocal (design ruling)


# ---------------------------------------------------------------- stage c: vocal
def voice_settings(ctx: Ctx):
    """The VoiceSettings for this build: --voice-config JSON if given, else the defaults for the language."""
    from scripts.music_symbolic import voice
    return voice.load_settings(getattr(ctx.args, "voice_config", None), ctx.song.lang)


def singer_dir(name: str) -> Path:
    """The voicebank folder whose character.yaml/.txt carries this name (CHiAKi when it is the default)."""
    import re
    from scripts.music_symbolic.build import OU_DATA
    if name == "CHiAKi v1.8.1":
        return CHIAKI
    for d in sorted((OU_DATA / "OpenUtau/Singers").iterdir()):
        for f in ("character.yaml", "character.txt"):
            if (d / f).exists():
                m = re.search(r'^name\s*[:=]\s*"?([^"\n]+?)"?\s*$', (d / f).read_text(encoding="utf-8-sig", errors="replace"), re.M)
                if m and m.group(1) == name:
                    return d
    raise FileNotFoundError(f"singer {name!r} not under {OU_DATA}")


def singer_args(vs) -> list:
    return ["--singer", vs.singer]


def harness(ctx: Ctx, args: list, name: str) -> None:
    src = REPO / "scripts/music_symbolic/ou_headless/Program.cs"
    if not OU_DLL.exists() or src.stat().st_mtime > OU_DLL.stat().st_mtime:
        run(["dotnet", "build", REPO / "scripts/music_symbolic/ou_headless/OuHeadless.csproj", "-c", "Release",
             "--artifacts-path", OU_DLL.parents[3]], ctx.out / "logs" / "harness_build.log")
    # The harness has crashed once with SIGSEGV (en_s5 pass 1, while Whisper ran on the other cores); the
    # same command then succeeded twice. Retry on a signal exit, never on a normal error.
    for attempt in range(3):
        try:
            run(["dotnet", OU_DLL] + args, ctx.out / "openutau" / f"{name}.log")
            return
        except RuntimeError as e:
            if "failed (-" not in str(e) or attempt == 2:
                raise
            (ctx.out / "openutau" / f"{name}.crash{attempt}.log").write_text(str(e))


def word_phonemes(ph_json: dict, song) -> dict[int, list[str]]:
    """Model symbols per word index, from the harness's per-note phoneme dump."""
    notes = ph_json["notes"]
    if len(notes) != len(song.vocal):
        raise RuntimeError(f"OpenUtau has {len(notes)} notes, the song {len(song.vocal)}")
    out: dict[int, list[str]] = {}
    for n, v in zip(notes, song.vocal):
        if n["Tone"] != v.pitch:
            raise RuntimeError(f"note {n['index']}: OpenUtau tone {n['Tone']} != {v.pitch}")
        if v.word >= 0:
            out.setdefault(v.word, []).extend(p["Phoneme"] for p in n["phonemes"])
    return out


def check_placement(ph_json: dict, song, vowels: set[str]) -> dict:
    """Every sung syllable's vowel starts inside its own note (the spike's check a), per word."""
    notes = ph_json["notes"]
    rows, bad, count_bad = [], [], []
    for w in song.words:
        idx = [i for i in w.notes if song.vocal[i].kind in ("word", "cont")]
        if not idx:
            continue
        phs = [p for i in w.notes for p in notes[i]["phonemes"]]
        vs = [p for p in phs if p["Phoneme"] in vowels]
        if len(vs) != len(idx):
            count_bad.append({"word": w.text, "notes": len(idx), "vowels": [p["Phoneme"] for p in vs]})
        for k, i in enumerate(idx):
            n = notes[i]
            v = vs[k] if k < len(vs) else None
            ok = v is not None and n["note_ms"] - 30 <= v["PositionMs"] < n["note_end_ms"]
            if not ok:
                bad.append({"note": i, "word": w.text, "syllable": song.vocal[i].syllable,
                            "vowel": v and v["Phoneme"], "vowel_ms": v and round(v["PositionMs"], 1),
                            "note_ms": round(n["note_ms"], 1)})
    errors = [p for n in notes for p in n["phonemes"] if p.get("Error")]
    return {"syllable_note_mismatches": len(bad), "mismatches": bad, "vowel_count_mismatches": count_bad,
            "phoneme_errors": len(errors), "harness_errors": ph_json.get("errors", [])}


def stage_vocal(ctx: Ctx) -> dict:
    from scripts.music_spec.lyrics import load_lyrics
    from scripts.music_symbolic import midi_io, stress, voice
    song = ctx.song
    lang = song.lang
    tempos = [tuple(x) for x in ctx.read_log("tempo")["tempo_map"]]
    ou = ctx.out / "openutau"
    vs = voice_settings(ctx)
    dsdict = singer_dir(vs.singer) / "dsdur" / f"dsdict-{lang}.yaml"
    phon = PHONEMIZER[lang]
    # 1. pass 1: the phonemizer's own reading, no hints
    midi_io.write_vocal_midi(song.vocal, tempos, {}, ctx.out / "midi" / "vocal_plain.mid", bars=song.spec.bars)
    harness(ctx, ["--in", ctx.out / "midi" / "vocal_plain.mid", "--out-dir", ou, "--name", "pass1",
                  "--phonemizer", phon, "--no-render"] + singer_args(vs), "pass1")
    p1 = json.loads((ou / "pass1.phonemes.json").read_text())
    eff = word_phonemes(p1, song)
    # 2. base G2P for every word of the lyric file
    lyr_path = REPO / json.loads(ctx.draft.with_suffix(".lyrics.json").read_text())["lyrics"]
    lyrics = load_lyrics(lyr_path)
    from scripts.music_symbolic.score import lyric_words
    all_words = sorted({w.text for w in lyric_words(lyrics)})
    (ou / "g2p_words.txt").write_text("\n".join(all_words) + "\n", encoding="utf-8")
    harness(ctx, ["--g2p-words", ou / "g2p_words.txt", "--lang", lang, "--g2p-out", ou / "g2p.json"], "g2p")
    g2p = json.loads((ou / "g2p.json").read_text())
    lyric_check = stress.check_lyric_file(lyrics, g2p)
    plan = stress.plan_overrides(song, g2p, eff, dsdict)
    vowels = {s for s in stress.load_symbols(dsdict) if stress._is_vowel_symbol(s, dsdict)}
    hints = plan["hints"] if vs.hints else {}
    # 3. pass 2: phonemes with the overrides (and the unreduced vowels, RU), not rendered
    written = midi_io.write_vocal_midi(song.vocal, tempos, hints, ctx.out / "midi" / "vocal.mid",
                                       bars=song.spec.bars)
    harness(ctx, ["--in", ctx.out / "midi" / "vocal.mid", "--out-dir", ou, "--name", "vocal_ph",
                  "--phonemizer", phon, "--no-render"] + singer_args(vs), "vocal_ph")
    p2 = json.loads((ou / "vocal_ph.phonemes.json").read_text())
    if vs.unreduce and lang == "ru":
        hints = voice.unreduce_hints(song, word_phonemes(p2, song), hints, vowels)
        written = midi_io.write_vocal_midi(song.vocal, tempos, hints, ctx.out / "midi" / "vocal.mid",
                                           bars=song.spec.bars)
        harness(ctx, ["--in", ctx.out / "midi" / "vocal.mid", "--out-dir", ou, "--name", "vocal_ph",
                      "--phonemizer", phon, "--no-render"] + singer_args(vs), "vocal_ph")
        p2 = json.loads((ou / "vocal_ph.phonemes.json").read_text())
    # 4. render, with the expression curves and the consonant offsets
    offsets = []
    if vs.consonant_min_ms > 0:
        lengthen = None if vs.consonant_classes == "all" else (voice.RU_VOICED if lang == "ru" else voice.EN_VOICED)
        offsets = voice.consonant_offsets(p2, vowels, vs.consonant_min_ms, lengthen)
    edits = voice.render_edits(vs, offsets)
    (ou / "edits.json").write_text(json.dumps(edits, ensure_ascii=False, indent=1))
    harness(ctx, ["--in", ctx.out / "midi" / "vocal.mid", "--out-dir", ou, "--name", "vocal",
                  "--phonemizer", phon, "--edits", ou / "edits.json"] + singer_args(vs), "vocal")
    p2 = json.loads((ou / "vocal.phonemes.json").read_text())
    eff2 = word_phonemes(p2, song)
    applied = {w: eff2.get(w) == h.split() for w, h in hints.items()}
    placement = check_placement(p2, song, vowels)
    wav = ou / "vocal.wav"
    (ctx.out / "audio" / "vocal_dry.wav").write_bytes(wav.read_bytes())
    wav.unlink()
    data = {"phonemizer": phon, "singer": vs.singer, "voice_settings": vs.as_dict(),
            "consonant_offsets": offsets, "hints_sent": hints, "steps": {"acoustic": 20, "variance": 40, "pitch": 10},
            "overrides": plan, "overrides_applied": applied, "lyric_file_check": {
                "file": str(lyr_path.relative_to(REPO)), "words": len(lyric_check),
                "agree": sum(1 for r in lyric_check if r["agrees"]),
                "disagree": [r for r in lyric_check if r["agrees"] is False],
                "unknown": [r for r in lyric_check if r["agrees"] is None], "rows": lyric_check},
            "placement": placement, "written_lyrics": written,
            "breaths": sum(v.kind == "breath" for v in song.vocal)}
    ctx.log("vocal", data)
    if not all(applied.values()):
        raise RuntimeError(f"phonetic hints not applied: {[w for w, ok in applied.items() if not ok]}")
    if placement["phoneme_errors"] or placement["harness_errors"]:
        raise RuntimeError(f"phonemizer errors: {placement['harness_errors'][:3]}")
    return {"overrides_changed_words": plan["changed"], "words_checked": plan["checked"],
            "lyric_file_disagree": len(data["lyric_file_check"]["disagree"]),
            "syllable_note_mismatches": placement["syllable_note_mismatches"],
            "vowel_count_mismatches": len(placement["vowel_count_mismatches"])}


# ---------------------------------------------------------------- stage d: piano
def stage_piano(ctx: Ctx) -> dict:
    out = ctx.out / "audio" / "piano_raw.wav"
    run([SFIZZ, "--sfz", SALAMANDER, "--midi", ctx.out / "midi" / "piano.mid", "--wav", out, "-s", str(SR)],
        ctx.out / "logs" / "sfizz_render.log")
    import soundfile as sf
    info = sf.info(str(out))
    data = {"sfz": str(SALAMANDER), "wav": str(out), "seconds": info.duration, "channels": info.channels,
            "samplerate": info.samplerate}
    ctx.log("piano", data)
    return data


# ---------------------------------------------------------------- stage e: mix + master
def expected_piano_onsets(ctx: Ctx) -> np.ndarray:
    import miditoolkit as mt
    m = mt.MidiFile(str(ctx.out / "midi" / "piano.mid"))
    t2s = m.get_tick_to_time_mapping()
    return np.array(sorted({round(float(t2s[n.start]), 4) for i in m.instruments for n in i.notes}))


def onsets(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    return librosa.onset.onset_detect(y=y, sr=sr, hop_length=256, units="time", backtrack=False)


def match(det: np.ndarray, exp: np.ndarray, win: float = 0.12) -> np.ndarray:
    """Signed error (det - exp) for each expected onset with a detection within `win`."""
    out = []
    for e in exp:
        if len(det) == 0:
            break
        j = int(np.argmin(np.abs(det - e)))
        if abs(det[j] - e) <= win:
            out.append(det[j] - e)
    return np.array(out)


def measure_piano_latency(piano: np.ndarray, exp: np.ndarray) -> dict:
    err = match(onsets(piano, SR), exp)
    med = float(np.median(err) * 1000) if len(err) else None
    return {"n": int(len(err)), "of": int(len(exp)), "median_ms": med,
            "p95_abs_ms": float(np.percentile(np.abs(err), 95) * 1000) if len(err) else None}


def lufs(x: np.ndarray) -> float:
    import pyloudnorm as pyln
    return float(pyln.Meter(SR).integrated_loudness(x))


def true_peak_db(x: np.ndarray) -> float:
    from scipy.signal import resample_poly
    y = resample_poly(x, 4, 1, axis=0)
    return float(20 * np.log10(np.max(np.abs(y)) + 1e-12))


def band_ratio_db(y: np.ndarray, lo: float, hi: float, ref_lo: float, ref_hi: float, frame: int = 2048) -> np.ndarray:
    """Per-frame energy ratio (dB) of band lo-hi to band ref_lo-ref_hi, voiced frames only."""
    from scipy.signal import stft
    f, _, Z = stft(y, SR, nperseg=frame)
    p = np.abs(Z) ** 2
    a = p[(f >= lo) & (f < hi)].sum(0)
    b = p[(f >= ref_lo) & (f < ref_hi)].sum(0)
    tot = p.sum(0)
    keep = tot > np.percentile(tot, 50)
    return 10 * np.log10((a[keep] + 1e-12) / (b[keep] + 1e-12))


def ffmpeg(args: list, log: Path) -> str:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin"] + [str(a) for a in args], capture_output=True, text=True)
    log.write_text(r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-1500:]}")
    return r.stderr


def vocal_chain(v: np.ndarray, deess: bool, td: str, logdir: Path) -> np.ndarray:
    """Dry synthetic vocal: high-pass 80 Hz, -2 dB at 300 Hz (boxiness), +1.5 dB presence at 3 kHz,
    -1 dB air shelf above 9 kHz, 2.5:1 compression, optional de-esser (ffmpeg deesser, gentle)."""
    import pedalboard as pb
    import soundfile as sf
    chain = pb.Pedalboard([pb.HighpassFilter(80), pb.PeakFilter(300, -2.0, 1.0), pb.PeakFilter(3000, 1.5, 0.9),
                           pb.HighShelfFilter(9000, -1.0, 0.7),
                           pb.Compressor(threshold_db=-20, ratio=2.5, attack_ms=10, release_ms=150)])
    y = chain(v.astype(np.float32), SR)
    if deess:
        a, b = f"{td}/v_in.wav", f"{td}/v_deess.wav"
        sf.write(a, y, SR, subtype="FLOAT")
        ffmpeg(["-y", "-i", a, "-af", "deesser=i=0.3:m=0.5:f=0.5", "-ar", SR, "-c:a", "pcm_f32le", b],
               logdir / "ffmpeg_deesser.log")
        y, _ = sf.read(b, dtype="float32")
    return y


# Reverb (diction study, 2026-12-21): the first finals used pedalboard's Reverb (Freeverb: parallel comb filters,
# room 0.72) at -13 dB on the vocal; Kirill heard "too much echo, reverb and metallic". Freeverb's combs ring at
# fixed pitches. The default is now a short synthetic plate (decaying decorrelated noise, RT60 ~1 s, high
# frequencies decaying faster) by convolution, sent lower. "freeverb" keeps the old send for A/B.
REVERB = {"kind": "plate", "rt60_s": 1.0, "vocal_predelay_s": 0.03, "piano_predelay_s": 0.02,
          "vocal_send_db": -21.0, "piano_send_db": -22.0}
REVERB_V1 = {"kind": "freeverb", "vocal_predelay_s": 0.035, "piano_predelay_s": 0.02,
             "vocal_send_db": -13.0, "piano_send_db": -19.0}


def plate_ir(rt60: float, sr: int = SR, seed: int = 7) -> np.ndarray:
    """Stereo (2, n) impulse response: decorrelated Gaussian noise under an exponential decay reaching -60 dB at
    rt60, split in three bands decaying at 1x / 0.7x / 0.45x of rt60 (low / mid / high: air absorbs highs),
    unit energy per channel. Deterministic (seeded)."""
    from scipy.signal import butter, sosfilt
    n = int(rt60 * 1.2 * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    out = np.zeros((2, n))
    for ch in range(2):
        noise = rng.standard_normal(n)
        lo = sosfilt(butter(2, 500, "lowpass", fs=sr, output="sos"), noise)
        mid = sosfilt(butter(2, [500, 4000], "bandpass", fs=sr, output="sos"), noise)
        hi = sosfilt(butter(2, 4000, "highpass", fs=sr, output="sos"), noise)
        y = sum(b * 10 ** (-3 * t / (rt60 * k)) for b, k in ((lo, 1.0), (mid, 0.7), (hi, 0.45)))
        y[: int(0.003 * sr)] *= np.linspace(0, 1, int(0.003 * sr))
        out[ch] = y / np.sqrt(np.sum(y ** 2))
    return out.astype(np.float32)


def reverb_send(x: np.ndarray, predelay: float = 0.035, cfg: dict | None = None) -> np.ndarray:
    """Stereo reverb return of a (2, n) send. cfg["kind"]: "plate" (convolution with plate_ir, high-passed
    200 Hz, low-passed 7 kHz) or "freeverb" (the v1 send: pedalboard Reverb)."""
    import pedalboard as pb
    cfg = cfg or REVERB
    if cfg["kind"] == "freeverb":
        fx = pb.Pedalboard([pb.HighpassFilter(200), pb.Delay(delay_seconds=predelay, feedback=0.0, mix=1.0),
                            pb.Reverb(room_size=0.72, damping=0.55, wet_level=1.0, dry_level=0.0, width=1.0),
                            pb.LowpassFilter(7000)])
        return fx(x.astype(np.float32), SR)
    from scipy.signal import fftconvolve
    pre = pb.Pedalboard([pb.HighpassFilter(200), pb.LowpassFilter(7000)])(x.astype(np.float32), SR)
    ir = plate_ir(cfg["rt60_s"])
    d = int(predelay * SR)
    out = np.zeros_like(pre)
    for ch in range(2):
        wet = fftconvolve(pre[ch], ir[ch])[: pre.shape[1] - d]
        out[ch, d:] = wet
    return out.astype(np.float32)


def tp_limit(x: np.ndarray, ceiling_db: float, window_ms: float = 8.0) -> np.ndarray:
    """Look-ahead brick-wall limiter on a 4x-oversampled copy (inter-sample peaks caught), back to SR.

    Gain needed per sample = min(1, ceiling / |peak over channels|); a centred minimum filter then a moving average
    of the same width give a smooth gain that is never above what any peak inside its window needs. Material under
    the ceiling passes at unity. (pedalboard's Limiter was used first; it is JUCE's maximiser, which normalises its
    threshold to 0 dBFS and over-limited the master by ~3 dB: review finding 1.)"""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    from scipy.signal import resample_poly
    up = resample_poly(x, 4, 1, axis=1).astype(np.float64)
    c = 10 ** (ceiling_db / 20)
    need = np.minimum(1.0, c / np.maximum(np.abs(up).max(axis=0), 1e-12))
    w = max(3, int(window_ms * 1e-3 * SR * 4) | 1)
    g = uniform_filter1d(minimum_filter1d(need, size=w, mode="nearest"), size=w, mode="nearest")
    return resample_poly(up * g, 1, 4, axis=1).astype(np.float32)


def master_to_target(mix: np.ndarray, target_lufs: float = -14.0, tp_max: float = -1.0) -> tuple[np.ndarray, dict]:
    """Gain to target LUFS; when that breaks the true-peak ceiling, limit (ceiling tp_max - 0.3 dB), re-trim the
    loudness, and lower the ceiling until the true peak is under tp_max - 0.1. Raises if it cannot get there."""
    from scripts.music_symbolic.mixmath import db_to_gain
    g0 = target_lufs - lufs(mix.T)
    y = mix * db_to_gain(g0)
    tp_before = true_peak_db(y.T)
    ceiling = tp_max - 0.3
    out, trim, tp = y, 0.0, tp_before
    if tp_before > tp_max - 0.1:
        for _ in range(10):
            lim = tp_limit(y, ceiling)
            trim = target_lufs - lufs(lim.T)
            out = lim * db_to_gain(trim)
            tp = true_peak_db(out.T)
            if tp <= tp_max - 0.1:
                break
            ceiling -= 0.2
        else:
            raise RuntimeError(f"master: true peak {tp:.2f} dBTP still above {tp_max - 0.1} at -14 LUFS")
    return out, {"gain_db": round(g0, 2), "true_peak_before_limiter_dbtp": round(tp_before, 2),
                 "limiter_ceiling_db": round(ceiling, 2) if tp_before > tp_max - 0.1 else None,
                 "trim_db": round(trim, 2), "limiter_gr_max_db": round(max(0.0, tp_before - tp), 2),
                 "lufs": round(lufs(out.T), 2), "true_peak_dbtp": round(tp, 2)}


def active_region(ctx: Ctx, n: int) -> slice:
    f = tempo_fn(ctx)
    sung = [v for v in ctx.song.vocal if v.kind != "breath"]
    a, b = f(sung[0].onset), f(sung[-1].onset + sung[-1].dur)
    return slice(int(a * SR), min(n, int(b * SR)))


def drum_stem(ctx: Ctx, n: int, reg: slice, lu_v: float) -> tuple[np.ndarray, float | None]:
    """(2, n) drum stem for a texture with drums (score log "drums"), set VOCAL_OVER_DRUMS_LU under the vocal over
    the sung region; zeros and None otherwise."""
    from scripts.music_symbolic import drums
    hits = [(h["onset_q"], h["kind"], h["vel"]) if "vel" in h else (h["onset_q"], h["kind"])
            for h in ctx.read_log("score").get("drums", [])]   # velocities: the pattern-engine kits
    if not hits:
        return np.zeros((2, n), np.float32), None
    d = drums.render(hits, tempo_fn(ctx), SR, n)
    ds = np.stack([d, d]).astype(np.float32)
    gain_db = balance_gain_db(lu_v, lufs(ds[:, reg].T), VOCAL_OVER_DRUMS_LU)
    return ds * db_to_gain(gain_db), gain_db


def stage_mix(ctx: Ctx) -> dict:
    import pedalboard as pb
    import soundfile as sf
    a = ctx.args
    name = ctx.draft.stem
    v, sr_v = sf.read(str(ctx.out / "audio" / "vocal_dry.wav"), always_2d=True, dtype="float32")
    p, sr_p = sf.read(str(ctx.out / "audio" / "piano_raw.wav"), always_2d=True, dtype="float32")
    assert sr_v == SR and sr_p == SR, (sr_v, sr_p)
    v = v.mean(1)
    p = p.T  # (2, n)
    # piano latency: measured on this render, constant shift
    exp = expected_piano_onsets(ctx)
    lat = measure_piano_latency(p.mean(0), exp)
    shift_ms = lat["median_ms"] if lat["median_ms"] is not None and 5 <= lat["median_ms"] <= 60 else PIANO_LATENCY_DEFAULT_MS
    k = int(round(shift_ms / 1000 * SR))
    p = np.concatenate([p[:, k:], np.zeros((2, k), np.float32)], axis=1)
    # de-ess decision: sibilant band (5-10 kHz) vs presence band (1-4 kHz) on voiced frames
    sib = band_ratio_db(v, 5000, 10000, 1000, 4000)
    sib_p95 = float(np.percentile(sib, 95))
    deess = sib_p95 > -3.0
    with tempfile.TemporaryDirectory() as td:
        vp = vocal_chain(v, deess, td, ctx.out / "logs")
        pp = pb.Pedalboard([pb.HighpassFilter(30), pb.PeakFilter(2800, -2.0, 1.0)])(p, SR)
        n = max(vp.shape[-1], pp.shape[-1]) + SR  # one second for the reverb tail
        vs = np.zeros((2, n), np.float32)
        vs[:, :len(vp)] = vp
        ps = np.zeros((2, n), np.float32)
        ps[:, :pp.shape[1]] = pp
        # balance: vocal loudness over the piano's, both measured where the voice sings
        reg = active_region(ctx, n)
        lu_v, lu_p = lufs(vs[:, reg].T), lufs(ps[:, reg].T)
        # 8 LU (was 6): the diction study measured master CER vs the dry vocal at 6, 8 and 10 LU
        target = a.vocal_over_piano_lu if a.vocal_over_piano_lu is not None else VOCAL_OVER_PIANO_LU
        piano_gain_db = balance_gain_db(lu_v, lu_p, target)
        ps *= db_to_gain(piano_gain_db)
        ds, drums_gain_db = drum_stem(ctx, n, reg, lu_v)
        rv = REVERB_V1 if getattr(a, "reverb", "plate") == "freeverb" else REVERB
        vw = reverb_send(vs, rv["vocal_predelay_s"], rv) * 10 ** (rv["vocal_send_db"] / 20)
        pw = reverb_send(ps, rv["piano_predelay_s"], rv) * 10 ** (rv["piano_send_db"] / 20)
        voc_stem, pno_stem = vs + vw, ps + pw
        mix = voc_stem + pno_stem + ds   # drums dry: no reverb send
        mix = pb.Pedalboard([pb.Compressor(threshold_db=-18, ratio=1.5, attack_ms=30, release_ms=250)])(mix, SR)
        # trim: the song ends TAIL_S after the last bar (the final chord rings out), with a FADE_S fade; sfizz
        # renders long release tails (a 29 s verse gave a 49 s file in the spike)
        end = min(n, int((tempo_fn(ctx)(ctx.song.end_q) + TAIL_S) * SR))
        mix, voc_stem, pno_stem, ds = mix[:, :end], voc_stem[:, :end], pno_stem[:, :end], ds[:, :end]
        fade = int(FADE_S * SR)
        ramp = np.linspace(1, 0, fade) ** 2
        for x in (mix, voc_stem, pno_stem, ds):
            x[:, -fade:] *= ramp
        # master: gain to -14 LUFS, then a 4x-oversampled limiter so the true peak stays under -1 dBTP; the gain is
        # re-trimmed after limiting. (ffmpeg loudnorm, used by music_pipeline_shard/postprocess.py, falls back to
        # its dynamic mode whenever gain alone would break -1 dBTP; it did on the first ru_s5 mix.)
        master, mlog = master_to_target(mix)
        fin = ctx.out / "final"
        (fin / "stems").mkdir(exist_ok=True)
        (fin / "stems" / ".gitignore").write_text("*.wav\n*.flac\n*.mp3\n*.ogg\n")
        flac = fin / f"{name}.flac"
        sf.write(flac, master.T, SR, subtype="PCM_24")
        ffmpeg(["-y", "-i", flac, "-c:a", "libmp3lame", "-b:a", "320k", fin / f"{name}.mp3"], ctx.out / "logs" / "mp3.log")
        # stems at mix level (before bus compression and master gain); summing them gives the premaster mix
        sf.write(fin / "stems" / f"{name}_vocal.flac", voc_stem.T, SR, subtype="PCM_24")
        sf.write(fin / "stems" / f"{name}_piano.flac", pno_stem.T, SR, subtype="PCM_24")
        sf.write(fin / "stems" / f"{name}_vocal_dry.flac", v, SR, subtype="PCM_24")
        if drums_gain_db is not None:
            sf.write(fin / "stems" / f"{name}_drums.flac", ds.T, SR, subtype="PCM_24")
    data = {"drums_gain_db": drums_gain_db, "vocal_over_drums_lu": VOCAL_OVER_DRUMS_LU if drums_gain_db is not None
            else None,"piano_latency": lat, "piano_shift_ms": shift_ms, "sibilance_p95_db": sib_p95, "deesser": deess,
            "vocal_lufs_active": lu_v, "piano_lufs_active_before_gain": lu_p, "vocal_over_piano_lu": target,
            "piano_gain_db": piano_gain_db, "reverb": rv,
            "master": mlog, "length_s": end / SR,
            "outputs": [str(flac), str(fin / f"{name}.mp3")] + [str(x) for x in sorted((fin / "stems").glob("*.flac"))]}
    ctx.log("mix", data)
    return {k: data[k] for k in ("piano_shift_ms", "deesser", "piano_gain_db", "length_s")} | \
        {"master": {k: mlog[k] for k in ("lufs", "true_peak_dbtp", "limiter_gr_max_db")}}


# ---------------------------------------------------------------- stage f: QC
def stage_qc(ctx: Ctx) -> dict:
    from scripts.music_symbolic import qc
    return qc.run_qc(ctx)

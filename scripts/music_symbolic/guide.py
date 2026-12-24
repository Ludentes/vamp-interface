"""Guides for ACE cover (moved from exp_output/final_v3/scripts/render_guides.py, which is now a thin wrapper): the build's DRY Awata vocal stem + a steady accompaniment, 1 bar of intro.

Derived from exp_output/ace_cover/scripts/render_guides_v2.py (v2 "steady" guides fixed the weak start: in cover
mode ACE copies the guide's form, so a long intro or a sparse verse comes straight back). Differences:
  * the vocal is the build's dry stem (final/stems/*_vocal_dry.flac, Awata Weak v3), not the reverberant one;
  * chord tones come from scripts/music_spec/spec.parse_chord (the staged drafts use extended chords: G9, Cadd9,
    sus, slash chords), not the triad/7th-only parser of the earlier guides;
  * one JSON per guide with what run_ace.py needs: name, bpm, seconds, keyscale (ACE text), audio, score_midi.
Usage: python -m scripts.music_symbolic.guide BUILD_DIR NAME OUT_DIR [--acc steady|build|electro|texture|none]
  [--no-carve] [--no-gate] [--overwrite] [--vibrato CENTS]
  (the build must use --tempo flat so the score MIDI is exact; an electro_swing build is always flat)
--acc: texture = a pattern-engine build (blues_shuffle, jazz_swing, soul_jazz_riff): its piano stem plus its kit from
the score log, each hit at its velocity, the drums as in electro.
--acc: steady = synthetic bass + 8th arpeggio + pad (default, the v2 guides'); build = the build's own Salamander piano
stem (deterministic accompaniment, real piano sound); electro = the build's piano stem (an electro_swing build: bass
and stabs) plus kick on every beat and clap on 2 and 4 synthesized from the score log, the drums ELECTRO_DRUMS_DB
under the vocal (RMS over the sung region); none = the dry vocal alone. Non-default guides are named NAME_acc-<kind>.
Clearance (2026-12-22, docs/research/2026-12-22-ace-cover-input-math.md, *Preventing overlaps in future guides*): the
band (accompaniment + kit) is carved under the voice per time-frequency cell, CARVE_MARGIN_DB under the voice wherever
the voice has energy and untouched elsewhere (carve()); then a gate (clearance()) measures voice minus band on sung
200 ms windows (on their sung 20 ms frames) at 300-3400 Hz, 1.5-4 kHz and 3-8 kHz and refuses the guide if the voice is under GATE_MARGIN_DB in more than
GATE_MAX_SHARE of them. The numbers go in the guide JSON ("clearance"). --no-carve keeps the old mix (named
NAME..._nocarve); --no-gate writes the guide even when the gate fails. Guides made before this have no "clearance" key
and are uncarved; the builder refuses to overwrite one under the same name (--overwrite to force). Why: the jazz guide's noise kit sat 16 dB over the voice at 3-8 kHz and ACE dropped the words.
--vibrato CENTS: add a 5.5 Hz vibrato of +-CENTS to the dry vocal (modulated delay line, onset-free; test of whether
the synthetic voice's steady pitch is what ACE copies as "ringing"). Named NAME..._vib<CENTS>.
"""
import json
import math
import sys
from pathlib import Path

import librosa
import mido
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.music_spec.harmony import parse_key  # noqa: E402
from scripts.music_spec.meter import Metre  # noqa: E402
from scripts.music_spec.spec import parse_chord  # noqa: E402
from scripts.music_symbolic.patterns import TEXTURES  # noqa: E402

SR = 48000
GUIDE_BLOCK = 1920 * 10   # samples: 10 latent frames of ACE
ELECTRO_DRUMS_DB = -6.0   # drums under the vocal (design ruling: "drums mixed 6 dB under the vocal")
ACC_KINDS = ("steady", "build", "electro", "texture", "none")
CARVE_MARGIN_DB = 10.0    # band at least this far under the voice in every time-frequency cell where the voice sings
CARVE_N_FFT, CARVE_HOP = 1024, 256          # 21 ms frames at 48 kHz
CARVE_FREQ_AVG = 9        # voice power averaged over 9 bins (~420 Hz): the level the band is set against, not the
                          # harmonic peaks (against peaks the band between harmonics stays as loud as the voice)
CARVE_RANGE_HZ = (250.0, 8000.0)  # only the voice's lanes are carved: bass/kick below and cymbal air above stay (groove)
CARVE_TIME_REACH = 19     # then spread over +-9 hops (+-50 ms), so consonant edges count
CARVE_FLOOR_DB = -40.0    # a frame counts as sung when the voice's (spread) frame level is within 40 dB of its
                          # 99th-percentile frame (not the single loudest: a click would raise the floor); while she sings, every frequency is carved, even where her own level is low (the
                          # jazz kit sat in 3-8 kHz, where the dry voice has little energy: a per-cell test left it)
GATE_BANDS = {"300-3400Hz": (300.0, 3400.0), "1.5-4kHz": (1500.0, 4000.0), "3-8kHz": (3000.0, 8000.0)}
# 1.5-4 kHz: the consonant/upper-formant lane; 300-3400 Hz alone is dominated by vowel energy below 1 kHz (review I4)
GATE_FRAME_S = 0.02       # sung-frame resolution inside a gate window
GATE_FRAME_FLOOR_DB = -30.0  # a frame is sung when the voice's frame level is within 30 dB of its 99th-percentile frame
GATE_MIN_SUNG_FRAMES = 1  # a window counts when it holds at least this many sung frames
GATE_MARGIN_DB = 6.0      # the voice must lead the band by this much on a sung window ...
GATE_MAX_SHARE = 0.10     # ... in all but this share of sung windows, in each gate band
GATE_WINDOW_S = 0.2       # one ACE code
PATTERN_TEXTURES = tuple(TEXTURES)        # the pattern-engine textures, derived (no hand copy)
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def midi_notes(path):
    """[(onset_s, offset_s, pitch)] from a MIDI file with tempo changes."""
    mf = mido.MidiFile(path)
    out, on = [], {}
    t, tempo = 0.0, 500000
    for msg in mido.merge_tracks(mf.tracks):
        if msg.time:
            t += mido.tick2second(msg.time, mf.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            on[msg.note] = t
        elif msg.type in ("note_off", "note_on") and msg.note in on:
            out.append((on.pop(msg.note), t, msg.note))
    return sorted(out)


def chord_tones(symbol):
    """-> (three chord tones as pcs ordered from the root: root, third or sus, fifth or the next tone; bass pc)."""
    c = parse_chord(0.0, symbol)
    rel = sorted((p - c.root) % 12 for p in c.pcs)
    third = next((r for r in rel if r in (3, 4)), next((r for r in rel if r in (2, 5)), rel[1 % len(rel)]))
    fifth = next((r for r in rel if r in (7, 6, 8)), rel[-1])
    return [(c.root + r) % 12 for r in (0, third, fifth)], c.bass


def env(n, a=0.02, r=0.08):
    e = np.ones(n)
    na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    e[:na] = np.linspace(0, 1, na)
    if nr:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def norm(x):
    return x / (np.max(np.abs(x)) + 1e-9) * 0.89


def piano_note(f, n, amp):
    tt = np.arange(n) / SR
    y = sum((0.6 ** (k - 1)) * np.sin(2 * np.pi * f * k * tt) * np.exp(-tt * (2.0 + 1.5 * k)) for k in range(1, 6))
    return amp * y * env(n, 0.004, 0.03)


def hz(p):
    return 440 * 2 ** ((p - 69) / 12)


def steady(chords, beat_s, t_from, t_to, total):
    """Bass on beats 1 and 3, continuous 8th arpeggio, soft pad. chords [(quarter, symbol)] on the build timeline."""
    y = np.zeros(total)
    spans = [(q, chords[i + 1][0] if i + 1 < len(chords) else math.inf, s) for i, (q, s) in enumerate(chords)]
    if spans[0][0] > 0:
        spans.insert(0, (0.0, spans[0][0], spans[0][2]))
    eighth = beat_s / 2
    t = math.ceil(t_from / eighth - 1e-9) * eighth
    while t < t_to - 1e-9:
        q = t / beat_s
        sym = next(s for a, b, s in spans if a <= q + 1e-6 < b)
        pcs, bass = chord_tones(sym)
        i0 = int(round((t - t_from) * SR))
        n = min(total - i0, int(1.2 * SR))
        if n <= 0:
            break
        step = int(round(q * 2))
        if step % 4 == 0:
            for p in (36 + bass, 48 + bass):
                y[i0:i0 + n] += piano_note(hz(p), n, 0.55)
        arp = [55 + ((pcs[j] - 55) % 12) for j in (0, 2, 1, 2)] + [67 + ((pcs[1] - 67) % 12)]
        y[i0:i0 + n] += piano_note(hz(arp[step % len(arp)]), n, 0.35)
        t += eighth
    for a, b, sym in spans:
        s0, s1 = max(a * beat_s, t_from), min(b * beat_s, t_to)
        if s1 <= s0:
            continue
        i0, i1 = int((s0 - t_from) * SR), min(total, int((s1 - t_from) * SR))
        tt = np.arange(i1 - i0) / SR
        for pc in chord_tones(sym)[0]:
            y[i0:i1] += 0.08 * np.sin(2 * np.pi * hz(60 + ((pc - 60) % 12)) * tt) * env(i1 - i0, 0.1, 0.3)
    return y


def carve(voice: np.ndarray, band: np.ndarray, margin_db: float = CARVE_MARGIN_DB) -> np.ndarray:
    """The band pulled down, in every frame where the voice sings and at every frequency, to margin_db under the
    voice's local level (power averaged over CARVE_FREQ_AVG bins, spread over CARVE_TIME_REACH frames); frames where
    the voice is silent keep gain 1 (the groove stays in the gaps), and so does everything outside CARVE_RANGE_HZ
    (bass and kick below, cymbal air above). Inside the range, where the voice is weak at a frequency, the band is
    cut hard there. Same length as band."""
    from scipy.ndimage import maximum_filter, uniform_filter
    V = np.abs(librosa.stft(voice, n_fft=CARVE_N_FFT, hop_length=CARVE_HOP))
    B = librosa.stft(band, n_fft=CARVE_N_FFT, hop_length=CARVE_HOP)
    Mv = np.sqrt(maximum_filter(uniform_filter(V ** 2, size=(CARVE_FREQ_AVG, 1)), size=(1, CARVE_TIME_REACH)))
    if not np.any(Mv > 0):
        return band.copy()
    frame = maximum_filter(np.sqrt(np.sum(V ** 2, axis=0)), size=CARVE_TIME_REACH)
    voiced = np.broadcast_to(frame > np.percentile(frame, 99) * 10 ** (CARVE_FLOOR_DB / 20), Mv.shape)
    target = Mv * 10 ** (-margin_db / 20)
    f = librosa.fft_frequencies(sr=SR, n_fft=CARVE_N_FFT)[:, None]
    lane = (f >= CARVE_RANGE_HZ[0]) & (f <= CARVE_RANGE_HZ[1])
    g = np.where(voiced & lane, np.minimum(1.0, target / (np.abs(B) + 1e-12)), 1.0)
    g = np.minimum(g, uniform_filter(g, size=(3, 3)))   # deepen cuts next to cuts; never raises a cell (no smoothing of
                                                         # isolated dips: the review measured no audible musical noise)
    return librosa.istft(B * g, hop_length=CARVE_HOP, n_fft=CARVE_N_FFT, length=len(band))


def _band_pass(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, len(x))


def _window_rms(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x) // w
    return np.sqrt(np.mean(x[: n * w].reshape(n, w) ** 2, axis=1)) if n else np.zeros(0)


def _sung_frames(voice: np.ndarray, floor_db: float) -> np.ndarray:
    """Per GATE_FRAME_S frame: True where the voice's level is within floor_db of its 99th-percentile frame (a
    percentile, so one click or breath pop does not raise the floor)."""
    f = int(GATE_FRAME_S * SR)
    lv = _window_rms(voice, f)
    if not lv.size or not np.any(lv > 0):
        return np.zeros(len(lv), bool)
    return lv > np.percentile(lv, 99) * 10 ** (floor_db / 20)


def clearance(voice: np.ndarray, band: np.ndarray) -> dict:
    """Voice minus band per GATE_WINDOW_S window (one ACE code), measured on that window's sung GATE_FRAME_S frames
    only (a phrase's first and last windows are part silence, where carve() leaves the band up on purpose, and a lone
    consonant between phrases still counts). Per GATE_BANDS band a window is gated when it holds >= GATE_MIN_SUNG_FRAMES
    sung frames and the voice's level there is over 10 % of its loudest gated window. Reports median and p10 in dB and
    the share of gated windows where the voice leads by less than GATE_MARGIN_DB. pass = every band's share <=
    GATE_MAX_SHARE and the voice is actually there (no sung windows at 300-3400 Hz fails: an empty or wrong stem)."""
    f = int(GATE_FRAME_S * SR)
    per = int(round(GATE_WINDOW_S / GATE_FRAME_S))
    sung_f = _sung_frames(voice, GATE_FRAME_FLOOR_DB)
    n_win = len(sung_f) // per
    sung_f = sung_f[: n_win * per].reshape(n_win, per) if n_win else np.zeros((0, per), bool)
    has = sung_f.sum(1) >= GATE_MIN_SUNG_FRAMES
    rep = {"margin_db": GATE_MARGIN_DB, "max_share": GATE_MAX_SHARE, "sung_windows": int(has.sum()), "bands": {}}
    ok, reason = True, []
    for name, (lo, hi) in GATE_BANDS.items():
        pv = _window_rms(_band_pass(voice, lo, hi), f)[: n_win * per] ** 2
        pb = _window_rms(_band_pass(band, lo, hi), f)[: n_win * per] ** 2
        pv, pb = (x.reshape(n_win, per) if n_win else np.zeros((0, per)) for x in (pv, pb))
        k = np.maximum(sung_f.sum(1), 1)
        ev = np.sqrt((pv * sung_f).sum(1) / k)
        eb = np.sqrt((pb * sung_f).sum(1) / k)
        gated = has & (ev > 0.1 * ev[has].max()) if has.any() and ev[has].max() > 0 else np.zeros(n_win, bool)
        if not gated.any():
            rep["bands"][name] = {"sung_windows": 0}
            if name == "300-3400Hz":
                ok = False
                reason.append("no sung windows at 300-3400 Hz (empty or wrong vocal stem?)")
            continue
        db = 20 * np.log10((ev[gated] + 1e-12) / (eb[gated] + 1e-12))
        share = float(np.mean(db < GATE_MARGIN_DB))
        rep["bands"][name] = {"sung_windows": int(gated.sum()), "median_db": round(float(np.median(db)), 2),
                              "p10_db": round(float(np.percentile(db, 10)), 2), "share_under": round(share, 4)}
        if share > GATE_MAX_SHARE:
            ok = False
            reason.append(f"{name}: voice under {GATE_MARGIN_DB:g} dB in {share:.0%} of sung windows")
    rep["pass"], rep["reason"] = bool(ok), "; ".join(reason)
    return rep


def overwrites_legacy_guide(path: Path) -> bool:
    """True when path is a guide JSON written before carving existed (no "clearance" key): rebuilding it under the
    same name would silently replace an uncarved guide with a carved one (review I1)."""
    if not path.exists():
        return False
    try:
        return "clearance" not in json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return True   # unreadable: treat as something not to overwrite blindly


def vibrato(x, cents, rate=5.5):
    """Frequency modulation by a sinusoidally modulated delay: d(t) = A sin(2 pi f t), instantaneous ratio 1 - d'(t),
    so the peak deviation 2 pi f A = 2**(cents/1200) - 1."""
    A = (2 ** (cents / 1200) - 1) / (2 * np.pi * rate)       # seconds
    n = np.arange(len(x))
    d = (A * (1 + np.sin(2 * np.pi * rate * n / SR))) * SR   # samples, >= 0
    return np.interp(n - d, n, x, left=0.0)


def sung_notes(notes, score):
    """Drop the breath ("AP") notes: they are not sung pitches, and counting them moved the intro start (review r2 M1).
    The build is --tempo flat, so a score onset in quarters maps to seconds by 60/bpm."""
    beat_s = 60.0 / score["bpm"]
    breaths = [x["onset_q"] * beat_s for x in score["vocal"] if x["kind"] == "breath"]
    return [n for n in notes if not any(abs(n[0] - b) < 0.02 for b in breaths)]


def write_midi(notes, shift, bpm, path):
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    ev = sorted([(on - shift, 1, p) for on, _, p in notes] + [(off - shift, 0, p) for _, off, p in notes],
                key=lambda e: (e[0], e[1]))  # note-offs before note-ons at the same time
    last = 0
    for t, kind, p in ev:
        tick = int(round(mido.second2tick(t, 480, mido.bpm2tempo(bpm))))
        tr.append(mido.Message("note_on", note=p, velocity=90 if kind else 0, time=tick - last))
        last = tick
    mf.save(path)


def build_piano(build: Path, t_from: float, total: int) -> np.ndarray:
    pst = next(p for p in (build / "final/stems").glob("*_piano.flac"))
    acc, _ = librosa.load(pst, sr=SR, mono=True)
    acc = acc[int(round(t_from * SR)):][:total]
    return np.pad(acc, (0, total - len(acc)))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def electro_drums(score: dict, notes, v: np.ndarray, t_from: float, total: int) -> np.ndarray:
    """The score log's drum hits (kick every beat, clap on 2 and 4; a pattern-engine kit's hits with their
    velocities) at the flat tempo, scaled so their RMS over the sung region is ELECTRO_DRUMS_DB under the vocal's."""
    from scripts.music_symbolic import drums
    beat_s = 60.0 / score["bpm"]
    hits = [(h["onset_q"], h["kind"], h["vel"]) if "vel" in h else (h["onset_q"], h["kind"]) for h in score["drums"]]
    d = drums.render(hits, lambda q: q * beat_s, SR, total, t0=t_from)
    a, b = int((notes[0][0] - t_from) * SR), int((notes[-1][1] - t_from) * SR)
    return d * (rms(v[a:b]) / (rms(d[a:b]) + 1e-12)) * 10 ** (ELECTRO_DRUMS_DB / 20)


texture_drums = electro_drums   # --acc texture: the same stem, read with each hit's velocity


def ace_keyscale(key: str) -> str:
    """ACE's keyscale text for a song's form key ("Eb -> F", "F dorian -> G dorian"): the target key's tonic,
    "minor" when its mode has a minor third, else "major" (ACE knows only major and minor)."""
    k = parse_key(key.split("->")[-1].strip())
    return f"{k.tonic} {'minor' if k.is_minor_third else 'major'}"


def score_metre(score: dict) -> Metre:
    """The song's meter from score.json "meter" (its first entry: ACE takes one time signature for the whole song);
    a score.json from before the meter slice has none and is 4/4."""
    ts, groups = (score.get("meter") or [[0.0, "4/4", None]])[0][1:]
    return Metre(ts, groups)


def meta_for(score: dict, **fields) -> dict:
    """The guide JSON's score-derived fields (bpm, key, ACE keyscale, meter, ACE time signature, bar length, chords)
    plus `fields` (name, build, paths and measurements from main)."""
    m = score_metre(score)
    bpm = score["bpm"]
    return {**fields, "bpm": bpm, "key": score["form"]["key"], "keyscale": ace_keyscale(score["form"]["key"]),
            "transpose_semitones": score["form"]["transpose_semitones"], "meter": m.ts, "meter_groups": m.groups,
            "ace_timesignature": m.ace_timesignature()[0], "bar_s": float(m.bar_quarters) * 60.0 / bpm,
            "chords": score["chords"]}


def whole_length(samples: int) -> int:
    """The next multiple of 10 latent frames (0.4 s). ACE's frames are 1920 samples, its codes 5 frames, its tokens 2.
    ComfyUI cuts any rest from both ends, so an uneven guide loses up to 20 ms at its start."""
    return -(-samples // GUIDE_BLOCK) * GUIDE_BLOCK


def main():
    build, name, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
    acc_kind = sys.argv[sys.argv.index("--acc") + 1] if "--acc" in sys.argv else "steady"
    if acc_kind not in ACC_KINDS:
        sys.exit(f"--acc must be one of {', '.join(ACC_KINDS)}, not {acc_kind!r}")
    built_texture = json.loads((build / "logs/score.json").read_text()).get("texture")
    if acc_kind == "electro" and built_texture != "electro_swing":
        sys.exit("--acc electro needs a build made with the electro_swing texture (a draft with style: electro_swing)")
    if acc_kind == "texture" and built_texture not in PATTERN_TEXTURES:
        sys.exit(f"--acc texture needs a build made with a pattern-engine texture ({', '.join(PATTERN_TEXTURES)}); "
                 f"this build's texture is {built_texture or 'nocturne'}")
    if acc_kind != "steady":
        name = f"{name}_acc-{acc_kind}"
    do_carve, gate = "--no-carve" not in sys.argv, "--no-gate" not in sys.argv
    if not do_carve and acc_kind != "none":
        name = f"{name}_nocarve"
    vib = float(sys.argv[sys.argv.index("--vibrato") + 1]) if "--vibrato" in sys.argv else 0.0
    if vib:
        name = f"{name}_vib{vib:g}"
    out.mkdir(parents=True, exist_ok=True)
    if acc_kind != "none" and overwrites_legacy_guide(out / f"{name}.json") and "--overwrite" not in sys.argv:
        sys.exit(f"{out / f'{name}.json'} is an uncarved guide from before 2026-12-22 (no clearance key); write the new "
                 "guide to another OUT_DIR or NAME, or pass --overwrite (an old uncarved guide is rebuilt with --no-carve under "
                 "the name NAME..._nocarve)")
    score = json.loads((build / "logs/score.json").read_text())
    notes = sung_notes(midi_notes(build / "midi/vocal_plain.mid"), score)
    bpm = score["bpm"]
    beat_s, bar_s = 60.0 / bpm, meta_for(score)["bar_s"]   # the first meter's bar (4/4 when score.json has none)
    shift_bars = max(0, math.floor(notes[0][0] / bar_s + 1e-6) - 1)   # one bar (+ pickup) before the voice
    t_from = shift_bars * bar_s
    t_end = (math.ceil(notes[-1][1] / bar_s - 1e-6) + 2) * bar_s      # two bars after the last note
    total = whole_length(int((t_end - t_from + 2.0) * SR))
    if acc_kind == "steady":
        acc = steady(score["chords"], beat_s, t_from, t_end, total)
    elif acc_kind in ("build", "electro", "texture"):
        acc = build_piano(build, t_from, total)
    else:
        acc = np.zeros(total)
    fade = np.ones(total)
    fade[-int(2.0 * SR):] = np.linspace(1, 0, int(2.0 * SR))
    acc *= fade
    stem = next((build / "final/stems").glob("*_vocal_dry.flac"))
    v, _ = librosa.load(stem, sr=SR, mono=True)
    v = v[int(round(t_from * SR)):][:total]
    v = np.pad(v, (0, total - len(v)))
    if vib:
        v = vibrato(v, vib)
    drums = None
    if acc_kind in ("electro", "texture"):
        drums = electro_drums(score, notes, v, t_from, total)
        drums *= fade
    clear = None
    if acc_kind == "none":
        mix = norm(v)
    else:
        voice = norm(v)
        band = 0.5 * norm(acc) + (drums / (np.max(np.abs(v)) + 1e-9) * 0.89 if drums is not None else 0)
        if do_carve:
            band = carve(voice, band)
        clear = {"carved": do_carve, "carve_margin_db": CARVE_MARGIN_DB if do_carve else None, **clearance(voice, band)}
        print(json.dumps({"clearance": clear}), flush=True)
        if not clear["pass"] and gate:
            sys.exit(f"guide {name}: clearance gate failed ({clear['reason']}) - {json.dumps(clear['bands'])}; "
                     "carve it, or pass --no-gate to write it anyway")
        mix = norm(voice + band)
    audio = out / f"{name}_guide.flac"
    sf.write(audio, np.stack([mix, mix], 1).astype(np.float32), SR)
    write_midi(notes, t_from, bpm, out / f"{name}_score.mid")
    pitches = [p for _, _, p in notes]
    meta = meta_for(score, **{
            "name": name, "build": str(build), "shift_bars": shift_bars, "shift_s": t_from, "seconds": total / SR,
            "audio": str(audio),
            "score_midi": str(out / f"{name}_score.mid"), "vocal_stem": str(stem),
            "vocal_range": [min(pitches), max(pitches)], "vocal_median": float(np.median(pitches)),
            "clearance": clear,
            "first_note_s": notes[0][0] - t_from, "last_note_off_s": notes[-1][1] - t_from, "n_notes": len(notes),
            "accompaniment": {"steady": "steady: bass on 1 and 3, 8th arpeggio, pad (synthetic)",
                              "build": "the build's Salamander piano stem",
                              "electro": "electro: the build's piano stem (bass, stabs) + synthetic kick and clap, "
                                         f"drums {ELECTRO_DRUMS_DB:g} dB under the vocal",
                              "texture": f"texture ({score.get('texture')}, feel {score.get('feel')}): the build's "
                                         "piano stem (bass, comping, riff) + its synthetic kit with velocities, "
                                         f"drums {ELECTRO_DRUMS_DB:g} dB under the vocal",
                              "none": "none (dry vocal only)"}[acc_kind]})
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("name", "bpm", "keyscale", "seconds", "first_note_s", "vocal_median")}))


if __name__ == "__main__":
    main()

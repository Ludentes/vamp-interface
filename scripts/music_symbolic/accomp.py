"""Stage b (part 1): deterministic Chopin-nocturne accompaniment from the chord track.

Left hand, per chord span: the bass (the chord's bass note: root, or the slash bass for an inversion) on the
span's first eighth, low (A1..G#2); then a broken-chord wave in eighths over a 3-4 note voicing placed above the
bass and below the melody. Voicings are chosen by voice leading (least total movement from the previous voicing),
with the guide tones first (3rd, 7th or 6th), then the 5th and the extensions written in the symbol (9, 11, 13 and
alterations), and the root only to fill.

Right hand, sparse: a soft two-note guide-tone chord on strong-beat chord changes while the voice sings, placed
between the left hand and the melody; a note is left out if it would double a melody pitch class or make a
semitone, major seventh or minor ninth with any melody note it sounds against. Where the draft has an instrumental
melody (YuE2 "Ins" voice, or the quoted intro) the right hand plays that melody instead.

Final bar of the song: the bass and a rising arpeggio, then the tonic chord held.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

BASS_LO, BASS_HI = 33, 44          # A1 .. G#2
LH_FLOOR = 40                      # lowest arpeggio tone (E2)
LH_CEIL = 57                       # highest arpeggio tone (A3): the octave under middle C stays free for the RH
MELODY_GAP = 3                     # accompaniment stays at least this far under the melody it sounds against
LH_MELODY_GAP = 5                  # the left hand a fourth under it
CLASH = {1, 11, 13}                # semitone, major seventh, minor ninth (mod-free distances)
EIGHTH = 0.5


@dataclass
class PNote:
    onset: float
    pitch: int
    dur: float
    vel: int
    hand: str     # LH | RH
    role: str     # bass | arp | support | melody | final


def chord_spans(chords, end_q: float):
    """(start, end, chord) per chord; the first chord also covers any time before it."""
    out = []
    for i, c in enumerate(chords):
        s = 0.0 if i == 0 else c.time
        e = chords[i + 1].time if i + 1 < len(chords) else end_q
        if e > s + 1e-9:
            out.append((s, e, c))
    return out


def tone_priority(c) -> list[int]:
    """Chord intervals above the root in voicing priority (the root last; it is in the bass already)."""
    iv = set(c.intervals)
    order = []
    # a sus chord's suspended 4th (or 2nd) stands in for the missing 3rd, so it gets the 3rd's slot
    third = (3, 4) if iv & {3, 4} else (5,) if 5 in iv else (2,)
    for group in (third, (10, 11, 9), (6, 7, 8), (1, 2, 3), (5, 6), (8, 9)):
        for x in group:
            if x in iv and x not in order:
                order.append(x)
    order += sorted(x for x in iv if x not in order and x != 0)
    return order + [0]


def melody_at(melody, s: float, e: float) -> list[int]:
    return [p for (t, p, d) in melody if t < e - 1e-9 and t + d > s + 1e-9]


def bass_pitch(c, prev: int | None) -> int:
    return low_pitch(c.bass, prev)


def low_pitch(pc: int, prev: int | None) -> int:
    """Pitch class `pc` in the bass range BASS_LO..BASS_HI, nearest `prev`; else C2 or above when possible."""
    cands = [p for p in range(BASS_LO, BASS_HI + 1) if p % 12 == pc]
    if prev is None:
        return cands[0] if cands[0] >= 36 or len(cands) == 1 else cands[-1]
    return min(cands, key=lambda p: (abs(p - prev), p))


def _best_voicing(c, lo: int, hi: int, prev: list[int] | None, sizes: tuple[int, ...]) -> list[int] | None:
    prio = tone_priority(c)
    pcs_sets = []
    for n in sizes:
        chosen = [(c.root + x) % 12 for x in prio[:n]]
        if len(set(chosen)) == n:
            pcs_sets.append(chosen)
    best = None
    for pcs in pcs_sets:
        options = [[p for p in range(lo, hi + 1) if p % 12 == pc] for pc in pcs]
        for combo in itertools.product(*options):
            v = sorted(combo)
            if v[-1] - v[0] > 16:
                continue
            if len(v) > 1 and v[0] < 48 and v[1] - v[0] < 3:
                continue
            if prev:
                cost = sum(abs(a - b) for a, b in zip(v, sorted(prev))) + 3 * abs(len(v) - len(prev))
            else:
                cost = abs((v[0] + v[-1]) / 2 - (lo + hi) / 2)
            cost += 0.5 * (sizes[0] - len(v))   # prefer more voices
            key = (cost, v)
            if best is None or key < best:
                best = key
        if best is not None:
            break
    return None if best is None else best[1]


def voicing(c, bass: int, top_limit: int, prev: list[int] | None, n_voices: int = 4) -> list[int]:
    """3-4 chord tones in [max(bass+7, LH_FLOOR), top_limit], each pitch class once, spread at most a 10th,
    no second at the bottom under C3; least movement from `prev`, else centred.

    When the melody is low (a lower tessitura, 2026-12-21) the window under it can be narrow: then 3 or 2 tones
    closer to the bass (from bass+3), and only if even that fails the old rule (a window of at least a sixth,
    which may reach above the melody). Every fallback uses the chord's own tones (a sus chord keeps its 4th)."""
    lo = max(bass + 7, LH_FLOOR)
    hi = min(top_limit, LH_CEIL)
    if hi >= lo + 4:
        v = _best_voicing(c, lo, hi, prev, (n_voices, 3))
        if v:
            return v
    lo2 = max(bass + 3, LH_FLOOR - 4)
    if hi >= lo2 + 2:
        v = _best_voicing(c, lo2, hi, prev, (3, 2))
        if v:
            return v
    hi = max(min(top_limit, LH_CEIL), lo + 9)
    v = _best_voicing(c, lo, hi, prev, (n_voices, 3))
    if v:
        return v
    prio = tone_priority(c)
    return sorted({lo + ((c.root + x - lo) % 12) for x in [0] + prio[:2]})


def voicing_v1(c, bass: int, top_limit: int, prev: list[int] | None, n_voices: int = 4) -> list[int]:
    """The v1 rule (before 33f720f), kept so `--tessitura none` rebuilds the v1 left hand note for note: one window
    [max(bass+7, LH_FLOOR), max(min(top_limit, LH_CEIL), lo+9)] (at least a sixth wide, so it may reach above a low
    melody), and a root-position triad from lo when nothing fits."""
    lo = max(bass + 7, LH_FLOOR)
    hi = max(min(top_limit, LH_CEIL), lo + 9)
    v = _best_voicing(c, lo, hi, prev, (n_voices, 3))
    if v:
        return v
    return sorted({lo + ((c.root + x - lo) % 12) for x in (0, 7, 12 + (3 if 3 in c.intervals else 4))})


def wave(v: list[int], n: int) -> list[int]:
    """n arpeggio tones over voicing v: up then down without repeating the turning note."""
    cyc = v + v[-2:0:-1] if len(v) > 2 else v
    return [cyc[i % len(cyc)] for i in range(n)]


def group_restarts(spec, s: float, e: float) -> list[float]:
    """The beat-group starts strictly inside the span (s, e) where the left-hand figure starts again: only in meters
    with a group longer than a quarter (compound and grouped meters: 6/8, 12/8, 9/8, 5/4 as 3+2, 7/8); in 2/4, 3/4
    and 4/4 the figure runs through the span as before."""
    out = []
    for b0, blen, _ in spec.bars:
        if b0 + blen <= s + 1e-9 or b0 >= e - 1e-9:
            continue
        m = spec.metre_at(b0)
        ends = list(m.group_starts[1:]) + [m.bar_quarters]
        if all(b - a <= 1 for a, b in zip(m.group_starts, ends)):
            continue
        out += [b0 + float(g) for g in m.group_starts if s + 1e-9 < b0 + float(g) < e - 1e-9]
    return out


def left_hand(song, rule: str | None = None, drop_crossing: bool = True) -> list[PNote]:
    """rule: "v1" (voicing_v1, no arpeggio tone left out) or "v2" (voicing's ladder, and an arpeggio tone that would
    sit less than MELODY_GAP under the melody is left out); None = song.form["accomp_rule"], else "v2".
    drop_crossing=False keeps those tones (check_rules counts them against the part as it would have been)."""
    rule = rule or getattr(song, "form", {}).get("accomp_rule", "v2")
    if rule not in ("v1", "v2"):
        raise ValueError(f"accompaniment rule {rule!r}")
    voice = voicing_v1 if rule == "v1" else voicing
    drop_crossing = drop_crossing and rule == "v2"
    melody = [(v.onset, v.pitch, v.dur) for v in song.vocal if v.kind != "breath"] + song.rh_melody
    out, prev_v, prev_b = [], None, None
    spans = chord_spans(song.chords, song.end_q)
    last_bar = song.spec.bars[-1]
    for s, e, c in spans:
        b = bass_pitch(c, prev_b)
        mel = melody_at(melody, s, e)
        top = min(mel) - LH_MELODY_GAP if mel else LH_CEIL
        v = voice(c, b, top, prev_v)
        prev_v, prev_b = v, b
        n = max(1, round((e - s) / EIGHTH))
        final = s >= last_bar[0] - 1e-9 and e >= song.end_q - 1e-9
        if final:  # last chord of the song: bass, rising arpeggio over two beats, then everything held
            rise = v[:4]
            out.append(PNote(s, b, e - s, 64, "LH", "final"))
            for k, p in enumerate(rise):
                t = s + (k + 1) * EIGHTH
                if t >= e - 1e-9:
                    break
                out.append(PNote(t, p, e - t, 52, "LH", "final"))
            continue
        out.append(PNote(s, b, e - s, 64, "LH", "bass"))
        tones = wave(v, n - 1)
        restarts = group_restarts(song.spec, s, e)
        for k, p in enumerate(tones):
            t = s + (k + 1) * EIGHTH
            if t >= e - 1e-9:
                break
            r = max((x for x in restarts if x <= t + 1e-9), default=None)
            if r is not None:   # the figure starts again from the bottom at each beat group (6/8, 5/4 as 3+2)
                p = wave(v, round((t - r) / EIGHTH) + 1)[-1]
            d = min(2 * EIGHTH, e - t)  # finger legato over two eighths; the pedal holds the rest
            sounding = melody_at(melody, t, t + d)
            if drop_crossing and sounding and p > min(sounding) - MELODY_GAP:
                continue                # a low melody note: this arpeggio tone is left out rather than cross it
            out.append(PNote(t, p, d, 50 + (4 if p == v[-1] else 0), "LH", "arp"))
    return out


def right_hand(song, lh: list[PNote]) -> list[PNote]:
    out = [PNote(t, p, d, 58, "RH", "melody") for t, p, d in song.rh_melody]
    vocal = [(v.onset, v.pitch, v.dur) for v in song.vocal if v.kind != "breath"]
    spans = chord_spans(song.chords, song.end_q)
    last_bar = song.spec.bars[-1]
    for s, e, c in spans:
        if s >= last_bar[0] - 1e-9 and e >= song.end_q - 1e-9:
            # final tonic chord: third and fifth (or root) in the middle register, after the arpeggio has risen
            lh_top = max(n.pitch for n in lh if n.onset >= s - 1e-9) if lh else 60
            pcs = [(c.root + x) % 12 for x in tone_priority(c)[:3]]
            t = s + 2.0 if e - s > 2.0 else s
            notes = _place(pcs, lh_top + 1, lh_top + 14, melody_at(vocal + song.rh_melody, t, e), 3)
            out += [PNote(t, p, e - t, 46, "RH", "final") for p in notes]
            continue
        sounding_ins = melody_at(song.rh_melody, s, min(e, s + 2.0))
        if sounding_ins:
            continue                                  # the right hand is busy with the instrumental melody
        bar = song.spec.bar_at(s)
        m = song.spec.metre_at(s)   # a beat-group start: the downbeat and the secondary strong position (4/4 beats
        #                             1 and 3, as before), or every group start in a bar of at most three groups
        pos = s - bar[0]
        strong = any(abs(pos - float(g)) < 1e-9 for g in m.group_starts) and \
            (m.weight(pos) >= 0.75 or len(m.group_starts) <= 3)
        if not strong:
            continue
        d = min(e - s, 2.0)
        mel = melody_at(vocal, s, s + d)
        if not mel:
            continue                                  # support only under the voice
        lh_top = max([n.pitch for n in lh if n.onset < s + d - 1e-9 and n.onset + n.dur > s + 1e-9] or [48])
        pcs = [(c.root + x) % 12 for x in tone_priority(c)[:2]]
        notes = _place(pcs, lh_top + 1, min(mel) - MELODY_GAP, mel, 2)
        if notes:  # two guide tones when they fit, otherwise the one that does
            out += [PNote(s, p, d, 40, "RH", "support") for p in notes]
    return out


def _place(pcs, lo, hi, melody_pitches, k):
    """Up to k notes, one per pitch class in order, in [lo, hi], highest first, skipping melody pitch classes and
    any pitch that clashes (semitone, major 7th, minor 9th) with a melody note."""
    mel_pcs = {p % 12 for p in melody_pitches}
    notes = []
    for pc in pcs:
        if pc in mel_pcs:
            continue
        cands = [p for p in range(hi, lo - 1, -1) if p % 12 == pc and not clashes(p, melody_pitches)
                 and all(abs(p - q) >= 3 for q in notes)]
        if cands:
            notes.append(cands[0])
        if len(notes) == k:
            break
    return sorted(notes)


def clashes(p: int, melody_pitches) -> bool:
    return any(abs(p - m) in CLASH for m in melody_pitches)


def accompaniment(song) -> list[PNote]:
    lh = left_hand(song)
    return sorted(lh + right_hand(song, lh), key=lambda n: (n.onset, n.pitch))


def pedal_events(song) -> list[tuple[float, int]]:
    """Legato (syncopated) pedal: up just before each chord change, down just after it."""
    ev = []
    for s, e, c in chord_spans(song.chords, song.end_q):
        if s > 0:
            ev.append((s - 0.02, 0))
        ev.append((s + 0.06, 127))
    ev.append((song.end_q, 0))
    return ev


LH_ARP_DROPPED_MAX_FRACTION = 0.05   # of the left hand's arpeggio tones; the v2 drafts drop 0-2 of ~150


def rules_broken(rules: dict) -> list[str]:
    """The rules a score must keep (build.stage_score raises on any)."""
    bad = [k for k in ("rh_doubles_melody_pc", "rh_clashes", "accomp_not_below_melody", "lh_spans_without_arp")
           if rules[k]]
    if rules["spans_with_correct_bass"] != rules["chord_spans"]:
        bad.append("spans_with_correct_bass")
    if rules["lh_arp_dropped"] > LH_ARP_DROPPED_MAX_FRACTION * max(rules["lh_arp_tones"], 1):
        bad.append("lh_arp_dropped")
    return bad


def check_rules(song, notes: list[PNote]) -> dict:
    """The voicing rules as numbers (used by tests and logged per song)."""
    vocal = [(v.onset, v.pitch, v.dur) for v in song.vocal if v.kind != "breath"]
    mel = vocal + song.rh_melody
    doubling = clash = above = 0
    for n in notes:
        if n.role in ("melody",):
            continue
        sounding = melody_at(vocal if n.hand == "RH" else mel, n.onset, n.onset + n.dur)
        if n.hand == "RH":
            doubling += any(p % 12 == n.pitch % 12 for p in sounding)
            clash += clashes(n.pitch, sounding)
        if n.role in ("arp", "support") and sounding and n.pitch > min(sounding) - MELODY_GAP:
            above += 1
    spans = chord_spans(song.chords, song.end_q)
    # Arpeggio tones the v2 rule left out (left_hand drops a tone rather than cross a low melody): counted against
    # the part as it would have been, so the "under the melody" rule can still fail for the left hand.
    pre = [n for n in left_hand(song, drop_crossing=False) if n.role == "arp"]
    kept = {(n.onset, n.pitch) for n in notes if n.hand == "LH" and n.role == "arp"}
    dropped = [n for n in pre if (n.onset, n.pitch) not in kept]
    crossing = [n for n in pre if (lambda snd: snd and n.pitch > min(snd) - MELODY_GAP)(
        melody_at(mel, n.onset, n.onset + n.dur))]
    emptied = sum(1 for s, e, c in spans
                  if any(s - 1e-9 <= n.onset < e - 1e-9 for n in pre)
                  and not any(s - 1e-9 <= o < e - 1e-9 for o, _ in kept))
    bass_ok = sum(1 for s, e, c in spans
                  for n in notes if n.role in ("bass", "final") and n.hand == "LH" and abs(n.onset - s) < 1e-9
                  and n.pitch % 12 == c.bass and BASS_LO <= n.pitch <= BASS_HI)
    return {"notes": len(notes), "lh": sum(n.hand == "LH" for n in notes), "rh": sum(n.hand == "RH" for n in notes),
            "rh_support_chords": len({n.onset for n in notes if n.role == "support"}),
            "rh_doubles_melody_pc": doubling, "rh_clashes": clash, "accomp_not_below_melody": above,
            "lh_arp_tones": len(pre), "lh_arp_crossing_melody": len(crossing), "lh_arp_dropped": len(dropped),
            "lh_spans_without_arp": emptied,
            "chord_spans": len(spans), "spans_with_correct_bass": bass_ok,
            "lowest": min(n.pitch for n in notes), "highest_lh": max(n.pitch for n in notes if n.hand == "LH")}


# ---------------------------------------------------------------- textures by style
# The nocturne texture above is the default; a style profile names its texture (Style.texture, composer-fundamentals
# design, *Style as data*). The blues, jazz and soul-jazz textures live in the pattern engine (patterns.TEXTURES). A
# style whose texture is built nowhere fails the build with its name: there is no silent fallback to the nocturne.
TEXTURES = ("nocturne", "electro_swing")

ES_BASS_RANGE = (BASS_LO, BASS_HI + 12)  # root A1..G#2 on 1, its fifth on 3, the root an octave up on the and of 4
ES_STAB_TOP = 72                         # stabs stay under C5 and MELODY_GAP under the melody they sound against
ES_STAB_DUR = 0.25                       # a sixteenth: short, dry stabs (no pedal)
ES_STAB_OFFSETS = (1.5, 3.5)             # the "and" of 2 and the "and" of 4 (quarters from the bar start)


def texture_for(style: str) -> str:
    """The accompaniment texture of a style (Style.texture); ValueError for an unknown style or a texture not built
    yet."""
    from scripts.music_spec.styles import STYLES
    from scripts.music_symbolic.patterns import TEXTURES as PATTERN_TEXTURES   # the pattern engine's textures
    st = STYLES.get(style)
    if st is None or (st.texture not in TEXTURES and st.texture not in PATTERN_TEXTURES):
        built = sorted(n for n, s in STYLES.items() if s.texture in TEXTURES or s.texture in PATTERN_TEXTURES)
        raise ValueError(f"no accompaniment texture for style {style!r}; textures exist for {built}")
    return st.texture


def _chord_at(spans, t: float):
    return next(c for s, e, c in spans if s - 1e-9 <= t < e - 1e-9)


def _bars(song):
    """4/4 bars (start, length) of the song; the electro texture is defined for 4/4 only."""
    out = []
    for start, length, meter in song.spec.bars:
        if tuple(meter) != (4, 4):
            raise ValueError(f"the electro_swing texture needs 4/4, bar at {start} is {meter}")
        out.append((start, length))
    return out


def electro_swing(song) -> list[PNote]:
    """Bass and piano stabs (drums are separate: drum_hits). Per 4/4 bar, on the written chord times (the texture
    does not anticipate a pushed melody note's chord):
      bass: the chord root on 1, the fifth on 3, the root an octave up on the "and" of 4;
      stabs: `voicing()` of the chord sounding at the "and" of 2 and the "and" of 4, raised an octave when that still
      sits MELODY_GAP under the melody, then any tone that would make a semitone, major seventh or minor ninth with a
      melody note sounding during the stab is left out (the clash rule of the right hand).
    The instrumental melody (YuE2 "Ins" voice or the quoted intro) is played as written, as in the nocturne.
    The last chord of the song: root and a held voicing on its onset."""
    melody = [(v.onset, v.pitch, v.dur) for v in song.vocal if v.kind != "breath"] + song.rh_melody
    spans = chord_spans(song.chords, song.end_q)
    out = [PNote(t, p, d, 58, "RH", "melody") for t, p, d in song.rh_melody]
    last_s, _, last_c = spans[-1]
    prev_v, prev_b = None, None
    for b0, blen in _bars(song):
        for off, kind in ((0.0, "root"), (2.0, "fifth"), (3.5, "octave")):
            t = b0 + off
            if t >= last_s - 1e-9:
                break
            c = _chord_at(spans, t)
            root = low_pitch(c.root, prev_b)
            if kind == "root":
                prev_b = root
            p = {"root": root, "fifth": root + 7, "octave": root + 12}[kind]
            nxt = min([e for s, e, _ in spans if s - 1e-9 <= t < e - 1e-9] + [b0 + blen])
            d = min({"root": 1.0, "fifth": 1.0, "octave": 0.5}[kind], nxt - t)
            out.append(PNote(t, p, d, 70 if kind == "root" else 62, "LH", "bass"))
        for off in ES_STAB_OFFSETS:
            t = b0 + off
            if t >= last_s - 1e-9:
                break
            c = _chord_at(spans, t)
            d = min(ES_STAB_DUR, song.end_q - t)
            sounding = melody_at(melody, t, t + d)
            top = min(sounding) - MELODY_GAP if sounding else ES_STAB_TOP
            b = bass_pitch(c, prev_b)
            v = voicing(c, b, top, prev_v, n_voices=3)
            prev_v = v
            if max(v) + 12 <= min(top, ES_STAB_TOP):
                v = [p + 12 for p in v]
            v = [p for p in v if not clashes(p, sounding) and not (sounding and p > min(sounding) - MELODY_GAP)]
            out += [PNote(t, p, d, 66, "RH", "stab") for p in v]
    root = low_pitch(last_c.root, prev_b)
    out.append(PNote(last_s, root, song.end_q - last_s, 70, "LH", "final"))
    sounding = melody_at(melody, last_s, song.end_q)
    top = min(sounding) - MELODY_GAP if sounding else ES_STAB_TOP
    v = [p for p in voicing(last_c, root, top, prev_v, n_voices=4) if not clashes(p, sounding)]
    out += [PNote(last_s, p, song.end_q - last_s, 56, "RH", "final") for p in v]
    return sorted(out, key=lambda n: (n.onset, n.pitch))


def drum_hits(song) -> list[tuple[float, str]]:
    """(onset in quarters, "kick" | "clap"): a kick on every beat of every bar, a clap on beats 2 and 4."""
    out = []
    for b0, blen in _bars(song):
        for k in range(int(round(blen))):
            out.append((b0 + k, "kick"))
            if k in (1, 3):
                out.append((b0 + k, "clap"))
    return out


def check_rules_electro(song, notes: list[PNote], hits: list[tuple[float, str]]) -> dict:
    """The electro_swing texture's rules as numbers (logged per song; build.stage_score raises on any broken)."""
    bars = _bars(song)
    beats = {round(b0 + k, 6) for b0, bl in bars for k in range(int(round(bl)))}
    kicks = {round(t, 6) for t, k in hits if k == "kick"}
    claps = {round(t, 6) for t, k in hits if k == "clap"}
    want_claps = {round(b0 + k, 6) for b0, _ in bars for k in (1, 3)}
    melody = [(v.onset, v.pitch, v.dur) for v in song.vocal if v.kind != "breath"] + song.rh_melody
    stabs = [n for n in notes if n.role == "stab"]
    off_grid = [n for n in stabs
                if not any(abs(n.onset - (b0 + o)) < 1e-9 for b0, _ in bars for o in ES_STAB_OFFSETS)]
    clash = [n for n in stabs if clashes(n.pitch, melody_at(melody, n.onset, n.onset + n.dur))]
    bass = [n for n in notes if n.hand == "LH"]
    out_of_range = [n for n in bass if not ES_BASS_RANGE[0] <= n.pitch <= ES_BASS_RANGE[1]]
    return {"texture": "electro_swing", "notes": len(notes), "bass_notes": len(bass), "stab_notes": len(stabs),
            "stab_onsets": len({n.onset for n in stabs}), "kicks": len(kicks), "claps": len(claps),
            "beats_without_kick": len(beats - kicks), "claps_off_2_4": len(claps - want_claps),
            "bars_missing_claps": len(want_claps - claps), "stabs_off_grid": len(off_grid), "stab_clashes": len(clash),
            "bass_out_of_range": len(out_of_range),
            "lowest": min(n.pitch for n in notes), "highest_stab": max((n.pitch for n in stabs), default=None)}


def rules_broken_electro(rules: dict) -> list[str]:
    return [k for k in ("beats_without_kick", "claps_off_2_4", "bars_missing_claps", "stabs_off_grid", "stab_clashes",
                        "bass_out_of_range") if rules[k]]

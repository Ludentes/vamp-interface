"""Vocal-render settings for the symbolic build: DiffSinger expression curves, sung (unreduced) Russian vowels and
longer voiced consonants. Decided by the diction study (exp_output/music_symbolic/ru_diction/report.md).

All three act on the OpenUtau project the harness renders:
- curves: a constant value per DiffSinger curve (tenc, brec, genc, velc ...) over the whole voice part, passed to
  the harness as --edits {"curves": ...};
- unreduce: Russian unstressed vowels sung as written (о -> o, not [ʌ]/[ə]) through the phonetic-hint path;
- consonant_min_ms: a voiced consonant (or every consonant, `consonant_classes`) between two vowels is lengthened
  to at least this many ms by starting it earlier, taking the time from the preceding vowel (which keeps at least
  VOWEL_KEEP of its length); the following vowel still starts on its note. Passed as --edits {"offsets": ...}.
"""
from __future__ import annotations

from dataclasses import dataclass, field

RU_VOICED = {"ru/b", "ru/bj", "ru/v", "ru/vj", "ru/g", "ru/gj", "ru/d", "ru/dj", "ru/z", "ru/zj", "ru/zh"}
EN_VOICED = {"en/b", "en/d", "en/g", "en/v", "en/dh", "en/z", "en/zh", "en/jh"}
VOWEL_KEEP = 0.55          # share of the preceding vowel that a lengthened consonant may not take
VOWEL_MIN_MS = 70.0

# Reduced CHiAKi RU vowels -> the vowel as written. ru/A ([ʌ]) and ru/a carry а/о/я unstressed; ru/E ([ɪ]) е/я/и;
# ru/Y ([ɨ]/[ə]) ы and schwa.
RU_LETTER_VOWEL = {"а": "ru/a", "о": "ru/o", "у": "ru/u", "ы": "ru/y", "э": "ru/e", "е": "ru/e", "ё": "ru/o",
                   "я": "ru/a", "ю": "ru/u", "и": "ru/i"}
RU_REDUCED = {"ru/A", "ru/E", "ru/Y", "ru/a"}


@dataclass
class VoiceSettings:
    curves: dict[str, float] = field(default_factory=dict)
    unreduce: bool = False
    consonant_min_ms: float = 0.0
    consonant_classes: str = "voiced"   # "voiced" | "all"
    hints: bool = True                   # the stress-override hint path (stress.py)
    singer: str = "CHiAKi v1.8.1"
    note_exp: dict[str, float] = field(default_factory=dict)   # e.g. {"clr": 4}: voice colour (subbank) index
    # Run the voicebank's DiffSinger pitch model ("Load rendered pitch") before rendering, so the vocal gets the
    # model's overshoot, drift and vibrato instead of OpenUtau's flat base pitch. Its expressiveness is the "pexp"
    # curve (0-100, OpenUtau default 100). Off by default (guide-voice research 2026-12-21, spike P1).
    load_rendered_pitch: bool = False
    # Phoneme symbols the pitch model must treat as vowels. Awata's pitch-model dictionary (dspitch/dsdict.yaml) types
    # ru/x (reduced vowel) as a stop and ru/y (ы) as a semivowel; OpenUtau then marks notes sung on them as rests and
    # gives them a neighbour's pitch (3-6 semitone errors). ["ru/x", "ru/y"] fixes the RU guides (guide_pitch_ru
    # spike, 2026-12-21). Acts only on the pitch model, so only with load_rendered_pitch; empty = unchanged.
    pitch_vowels: list[str] = field(default_factory=list)

    def __post_init__(self):
        # fail at load time, before any harness pass: a bare string would be split into characters
        if not isinstance(self.pitch_vowels, list) or not all(isinstance(v, str) and v for v in self.pitch_vowels):
            raise ValueError(f"pitch_vowels must be a list of phoneme symbols, got {self.pitch_vowels!r}")
        if self.pitch_vowels and not self.load_rendered_pitch:
            raise ValueError("pitch_vowels acts on the pitch model only: set load_rendered_pitch too")

    def as_dict(self) -> dict:
        d = {"curves": self.curves, "unreduce": self.unreduce, "consonant_min_ms": self.consonant_min_ms,
             "consonant_classes": self.consonant_classes, "hints": self.hints, "singer": self.singer,
             "note_exp": self.note_exp}
        if self.load_rendered_pitch:   # only when on, so the default build logs stay as they were
            d["load_rendered_pitch"] = True
        if self.pitch_vowels:
            d["pitch_vowels"] = list(self.pitch_vowels)
        return d


def render_edits(vs: VoiceSettings, offsets: list[dict]) -> dict:
    """The harness --edits content for the render pass. The load_rendered_pitch key is written only when it is on:
    the default file is unchanged, and so is the default render."""
    e = {"curves": vs.curves, "note_exp": vs.note_exp, "offsets": offsets}
    if vs.pitch_vowels and not vs.load_rendered_pitch:
        raise ValueError("pitch_vowels acts on the pitch model only: set load_rendered_pitch too")
    if vs.load_rendered_pitch:
        e["load_rendered_pitch"] = True
    if vs.pitch_vowels:
        e["pitch_vowels"] = list(vs.pitch_vowels)
    return e


def unreduce_hints(song, effective: dict[int, list[str]], hints: dict[int, str], vowels: set[str]) -> dict[int, str]:
    """Hints that sing each unstressed Russian vowel as written. `effective` holds the symbols the phonemizer
    produced (with the stress hints applied). Words whose vowel count differs from their syllable count are left
    alone. Returns a new hint dict (stress hints kept, unreduced where a vowel changed)."""
    out = dict(hints)
    for w in song.words:
        syms = hints[w.index].split() if w.index in hints else effective.get(w.index)
        if not syms or not w.syllables:
            continue
        vpos = [i for i, s in enumerate(syms) if s in vowels]
        if len(vpos) != len(w.syllables):
            continue
        new = list(syms)
        for k, i in enumerate(vpos):
            letters = [ch for ch in w.syllables[k].lower() if ch in RU_LETTER_VOWEL]
            if len(letters) != 1 or (w.stress is not None and k == w.stress) or len(w.syllables) == 1:
                continue
            if syms[i] in RU_REDUCED:
                new[i] = RU_LETTER_VOWEL[letters[0]]
        if new != syms:
            out[w.index] = " ".join(new)
    return out


def consonant_offsets(ph_json: dict, vowels: set[str], min_ms: float, lengthen: set[str] | None) -> list[dict]:
    """Phoneme offsets (ticks, harness --edits format) that lengthen consonants in clusters between two vowels.

    Each cluster ends where the next vowel starts (on its note) and grows backwards into the vowel before it.
    `lengthen`: the consonants to bring up to min_ms (None = every consonant)."""
    seq = []  # (note index, phoneme index, symbol, start ms, dur ms, ticks per ms)
    for n in ph_json["notes"]:
        span = n["note_end_ms"] - n["note_ms"]
        tpm = n["dur_ticks"] / span if span > 0 else 0.96
        for p in n["phonemes"]:
            seq.append((n["index"], p.get("PhonemeIndex", n["phonemes"].index(p)), p["Phoneme"], p["PositionMs"],
                        p["DurationMs"], tpm))
    out = []
    i = 0
    while i < len(seq):
        if seq[i][2] not in vowels:
            i += 1
            continue
        j = i + 1
        while j < len(seq) and seq[j][2] not in vowels and seq[j][2] not in ("AP", "SP"):
            j += 1
        if j >= len(seq) or seq[j][2] not in vowels or j == i + 1:
            i = j if j > i else i + 1
            continue
        cluster = seq[i + 1:j]
        v = seq[i]
        # the cluster must directly follow the vowel (no gap) for the vowel to give up time
        if abs((v[3] + v[4]) - cluster[0][3]) > 2:
            i = j
            continue
        want = [max(c[4], min_ms) if (lengthen is None or c[2] in lengthen) else c[4] for c in cluster]
        extra = sum(want) - sum(c[4] for c in cluster)
        room = max(0.0, min(v[4] * (1 - VOWEL_KEEP), v[4] - VOWEL_MIN_MS))
        if extra > 0 and room > 0:
            scale = min(1.0, room / extra)
            want = [c[4] + (w - c[4]) * scale for c, w in zip(cluster, want)]
            start = cluster[-1][3] + cluster[-1][4] - sum(want)  # cluster end (next vowel onset) is fixed
            t = start
            for c, w in zip(cluster, want):
                shift_ms = t - c[3]
                ticks = int(round(shift_ms * c[5]))
                if ticks != 0:
                    out.append({"note": c[0], "index": c[1], "offset": ticks, "symbol": c[2],
                                "from_ms": round(c[4], 1), "to_ms": round(w, 1)})
                t += w
        i = j
    return out


# Defaults per language, chosen by the diction study (exp_output/music_symbolic/ru_diction/report.md): tension -20
# lowers CHiAKi's buzzy 4-8 kHz harmonicity (14.7 -> 10.8 dB at a median of E4) with no measurable diction cost;
# tension -40 cost diction on ru_s5. Unreduced vowels, longer consonants, other curves and dropping the stress
# hints showed no gain beyond the metric's noise, so they stay off. They apply only when no --voice-config is given.
DEFAULTS: dict[str, dict] = {"ru": {"curves": {"tenc": -20}}, "en": {"curves": {"tenc": -20}}}
# Named presets for --voice-config. "v1" = the pre-study render (no curves): VoiceSettings() as it stands.
PRESETS: dict[str, dict] = {"v1": {}}


def load_settings(path, lang: str) -> VoiceSettings:
    """VoiceSettings for one language.

    - None: DEFAULTS[lang].
    - A preset name (PRESETS, e.g. "v1"): that preset.
    - A JSON file, {"ru": {...}, "en": {...}} or a flat dict: the file is the whole configuration. It starts from
      VoiceSettings() (no curves), not from DEFAULTS, so `{}` is the pre-study render (review of 33f720f). A
      per-language file without an entry for `lang` gives DEFAULTS[lang].
    The result never shares dicts with DEFAULTS or PRESETS."""
    import copy
    import json
    from pathlib import Path
    if path is None:
        d = DEFAULTS.get(lang, {})
    elif str(path) in PRESETS:
        d = PRESETS[str(path)]
    else:
        raw = json.loads(Path(path).read_text())
        per_lang = any(k in raw for k in ("ru", "en"))
        if per_lang:
            d = raw[lang] if isinstance(raw.get(lang), dict) else DEFAULTS.get(lang, {})
        else:
            d = raw
    return VoiceSettings(**copy.deepcopy(d))

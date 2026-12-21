"""Style knowledge shared by the staged composer and the scorers: the Style profiles and their registry.

Why a module of its own: staged.py (the stage validators), spec.py, score_spec.py, phrase_check.py and align.py
all apply the same style rules, and score_spec must not import staged. Each imports this module instead
(docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *Boundaries*).
"""
from __future__ import annotations

from dataclasses import dataclass, field

METERS = {"2/4": 16, "3/4": 24, "4/4": 32, "6/8": 24, "12/8": 48}  # bar length in 32nds


@dataclass(frozen=True)
class Cadence:
    """A cadence as a pattern over chord readings (harmony.ChordReading) on harmonic arrival (composer-fundamentals
    design, *Cadences on harmonic arrival*). Pattern keys: `degree` (int), `function` (str), `kind` (str or
    frozenset), `quality` (frozenset of chord_quality classes), `quality_major` (used instead of `quality` in a key
    with a major third). `approach` None: any chord (or none) before the arrival."""
    name: str
    approach: dict | None
    arrival: dict
    skeleton_degrees: frozenset   # scale degrees the skeleton may end on
    needs: str                    # plain-language description for violations

    def matches(self, approach, arrival, key) -> bool:
        """Does (approach, arrival), as Progression.arrival gives them, fit this pattern in this key?"""
        if not _fits(self.arrival, arrival, key):
            return False
        return self.approach is None or (approach is not None and _fits(self.approach, approach, key))

    def arrives(self, arrival, key) -> bool:
        """The arrival alone fits (the score's tonic and half-cadence tests)."""
        return _fits(self.arrival, arrival, key)


def _fits(pattern: dict, r, key) -> bool:
    if r is None:
        return False
    if "degree" in pattern and r.degree != pattern["degree"]:
        return False
    if "function" in pattern and r.function != pattern["function"]:
        return False
    if "kind" in pattern:
        k = pattern["kind"]
        if r.kind != k if isinstance(k, str) else r.kind not in k:
            return False
    quals = pattern.get("quality")
    if "quality_major" in pattern and not key.is_minor_third:
        quals = pattern["quality_major"]
    return quals is None or r.quality in quals


@dataclass(frozen=True)
class MenuEntry:
    """One entry of a style's chord menu: the reading of a chord whose figure (read in the local key) matches.
    An override table, never an allow-list: an entry decides kind and function for that figure. An applied figure
    (`V7/ii`) is permission only: harmony still checks its target (composer-fundamentals design, *Order of
    reading*)."""
    figure: str      # our display figure in the local key: "I7", "bVI7", "IV7"
    kind: str        # one of harmony.KINDS
    function: str    # one of harmony.FUNCTIONS
    explain: str     # plain language for briefs and messages
    handbook: str    # the handbook section that teaches it


@dataclass(frozen=True)
class Style:
    """Everything stylistic the validators use, so the stage order stays and the rules change per style.

    Pitch stays 12-tone MIDI everywhere; a microtonal style would need cents through spec, compose and render,
    which is deliberately out of scope (docs/research/2026-12-20-composing-process-handbook.md, *Styles*).
    """
    name: str
    roles: dict                # root interval above the tonic -> role; anything else is "other"
    cadences: dict             # name -> Cadence
    final: str                 # the cadence the song must end with
    closing: frozenset         # cadences that sound final (a comma mid-section must not get one)
    open_: frozenset           # cadences that leave a question (at least one line needs one)
    stable_extensions: tuple = ()   # intervals above the root sung as chord tones besides the chord's own
    leading_tone_rises: bool = True
    seventh_falls: bool = True
    skeleton_step_share: float = 0.75
    skeleton_max_leap: int = 9
    gap_fill_from: int = 7
    max_leap: int = 12
    max_range: int = 15
    stress_on_beat: float = 0.8
    max_short_share: float = 0.2
    max_equal_run: int = 4  # equal note lengths in a row within a line; rated drafts rarely exceed 4
    handbook: tuple = field(default=("How chords are built", "How chords resolve"))
    # Fields added for the jazz profiles (electro-swing design, *Components*); each default reproduces the
    # common-practice behaviour that was hard-coded before.
    meters: frozenset = frozenset(METERS)        # plan: allowed meters
    bpm_range: tuple = (50, 140)                 # plan: allowed tempo, inclusive
    start_on_tonic: bool = True                  # harmony: line 1 starts on the home chord
    section_bars_multiple: int = 1               # plan: the bars of each lyric section sum to a multiple of this
    extensions: dict = field(default_factory=dict)  # chord quality (chord_quality) -> intervals above the root
    #                                                 sung as chord tones besides the chord's own
    role_needs_quality: bool = False             # D only for dominant-quality chords; ii as PD only as m7, ø7 or m
    blue_notes: dict = field(default_factory=dict)  # "major"/"minor" -> intervals above the tonic heard as colour
    min_syllable_s: float = 0.15                 # rhythm and score_spec gate G5: shortest sung syllable
    push_offsets: tuple = ()                     # eighths: a stressed syllable this far before a beat may be
    #                                              felt on it (felt_position); () = no pushes
    max_push_share: float = 0.0                  # per song: pushed stressed syllables / all stressed syllables
    chord_menu: tuple = ()                       # MenuEntry overrides: these figures read as listed (harmony)

    def chord_tones(self, c) -> frozenset:
        """The chord's own tones, plus the extensions this style sings as chord tones on that chord quality.
        `stable_extensions` (the older field, kept for existing callers) applies to every quality."""
        ext = tuple(self.stable_extensions) + tuple(self.extensions.get(chord_quality(c), ()))
        return frozenset(c.pcs) | {(c.root + i) % 12 for i in ext}

    def role(self, c, tonic: int) -> str:
        r = self.roles.get((c.root - tonic) % 12, "other")
        if self.role_needs_quality:
            q = chord_quality(c)
            if r == "D" and q != "dom":
                return "other"
            if r == "PD" and (c.root - tonic) % 12 == 2 and q not in ("m7", "hdim7", "m"):
                return "other"
        return r

    def blue_pcs(self, tonic: int, minor: bool) -> frozenset:
        return frozenset((tonic + i) % 12 for i in self.blue_notes.get("minor" if minor else "major", ()))


def chord_quality(c) -> str:
    """A chord's quality class, read from its intervals so every spelling maps the same way:
    dom (major 3rd + minor 7th, or a 7sus), maj (major 3rd without a minor 7th: triad, 6, 6/9, maj7, add9),
    m7, m6, mmaj7, m (minor triad, madd9), hdim7 (ø7), dim7, dim, aug, sus, other."""
    iv = c.intervals
    if c.dominant:
        return "dom"
    if 4 in iv:
        return "aug" if 8 in iv and 7 not in iv and not iv & {9, 10, 11} else "maj"
    if 3 in iv:
        if 6 in iv and 7 not in iv:
            return "dim7" if 9 in iv else "hdim7" if 10 in iv else "dim"
        if 10 in iv:
            return "m7"
        if 11 in iv:
            return "mmaj7"
        if 9 in iv:
            return "m6"
        return "m"
    if iv & {2, 5}:
        return "sus"
    return "other"


def weight(pos: float, meter: str) -> float:
    """Metric weight of a position in eighths from the bar start: 1 downbeat, 0.75 mid-bar, 0.5 beat.
    (Moved here from staged.py unchanged, so the push rule and the stage validators read the same grid.)"""
    bar = METERS[meter] / 4
    pos %= bar
    beat = 3.0 if meter.endswith("/8") else 8 / int(meter.split("/")[1])
    if abs(pos) < 1e-6:
        return 1.0
    nb = round(bar / beat)
    if nb % 2 == 0 and nb >= 2 and abs(pos - bar / 2) < 1e-6:
        return 0.75
    if abs(pos / beat - round(pos / beat)) < 1e-6:
        return 0.5
    return 0.25


def felt(p: float, next_onset: float | None, offsets, weight_at) -> float:
    """The push rule on any time unit: a stressed syllable at p, between beats (weight_at(p) < 0.5), is felt at
    p + d for the first offset d whose position has weight >= 0.5 when no next syllable starts at or before p + d
    (the syllable is held, or a rest runs through it). Otherwise it is felt where it is sung."""
    if not offsets or weight_at(p) >= 0.5:
        return p
    for d in offsets:
        if weight_at(p + d) >= 0.5 and (next_onset is None or next_onset > p + d + 1e-9):
            return p + d
    return p


def felt_position(onset: float, next_onset: float | None, meter: str, style: "Style") -> float:
    """The push rule in eighths (the stage validators' unit): `onset` and `next_onset` (the next syllable's onset,
    None if none follows) from the same origin, which must be a bar start. A style without pushes (common
    practice) gives back `onset` unchanged."""
    return felt(onset, next_onset, style.push_offsets, lambda x: weight(x, meter))


# Cadence patterns (Task 8). Common practice's dominant is the chord on degree 5 (today's roles: only V and V7 approach
# a cadence, any quality); a tritone substitute or backdoor dominant is no V there.
_CP_DOMINANT = {"function": "D", "degree": 5}
_TONIC = {"degree": 1, "function": "T"}            # a Picardy third is a tonic arrival too (kind picardy, function T)
COMMON_PRACTICE = Style(
    name="common_practice",
    roles={0: "T", 7: "D", 5: "PD", 2: "PD", 9: "TS", 8: "TS"},  # TS: tonic substitute (vi, or VI in minor)
    cadences={"PAC": Cadence("PAC", _CP_DOMINANT, _TONIC, frozenset({1}), "V (or V7) then I at the end of the line"),
              "IAC": Cadence("IAC", _CP_DOMINANT, _TONIC, frozenset({3, 5}), "V then I"),
              "HC": Cadence("HC", None, _CP_DOMINANT, frozenset({2, 5, 7}), "the line to end on V"),
              "PC": Cadence("PC", {"function": "S"}, _TONIC, frozenset({1, 3, 5}), "IV then I"),
              "DC": Cadence("DC", _CP_DOMINANT, {"degree": 6}, frozenset({1, 3, 6}), "V then vi (VI in minor)")},
    final="PAC", closing=frozenset({"PAC"}), open_=frozenset({"HC", "DC"}))
# Electro-swing (Kirill's first jazz target, 2026-12-21): design docs/superpowers/specs/
# 2026-12-21-electro-swing-profile-design.md, *Components*; numbers from the research report
# docs/research/sources/2026-12-21-jazz-style/report.md, *Rules for our jazz profile*, electro_swing table.
_ES_TONIC = frozenset({"maj", "m", "m6", "m7"})  # I, I6, I6/9, Imaj7; i, im6, im7 (not im(maj7))
_ES_TONIC_MAJOR = frozenset({"maj"})             # in a major key only I, I6, I6/9, Imaj7: no minor tonic (review)
# a dominant is a seventh chord: V7, the tritone substitute bII7 or the backdoor bVII7 (today's roles 7, 1, 10 with
# role_needs_quality)
_ES_DOMINANT = {"function": "D", "quality": frozenset({"dom"}),
                "kind": frozenset({"diatonic", "tritone_sub", "backdoor"})}
_ES_CLOSE = {"degree": 1, "function": "T", "quality": _ES_TONIC, "quality_major": _ES_TONIC_MAJOR}
ELECTRO_SWING = Style(
    name="electro_swing",
    # bII7 (tritone substitute) and bVII7 (backdoor) are dominants too; role_needs_quality keeps D for
    # dominant-quality chords and the ii as PD for m7, ø7 or m
    roles={0: "T", 7: "D", 1: "D", 10: "D", 5: "PD", 2: "PD", 9: "TS", 8: "TS"},
    cadences={"PAC": Cadence("PAC", _ES_DOMINANT, _ES_CLOSE, frozenset({1}),
                             "V7 (or another dominant seventh: bII7, bVII7) then the tonic (i, im6, im7, "
                             "I, I6 or I6/9) at the end of the line"),
              "IAC": Cadence("IAC", _ES_DOMINANT, _ES_CLOSE, frozenset({3, 5}), "V7 then I"),
              "HC": Cadence("HC", None, _ES_DOMINANT, frozenset({2, 5, 7}),
                            "the line to end on V7 (a dominant seventh)"),
              "PC": Cadence("PC", {"function": "S"}, _TONIC, frozenset({1, 3, 5}), "IV then I"),
              "DC": Cadence("DC", _ES_DOMINANT, {"degree": 6}, frozenset({1, 3, 6}), "V7 then vi (VI in minor)")},
    final="PAC", closing=frozenset({"PAC"}), open_=frozenset({"HC", "DC"}),
    # F10: today's roles read a tonic-rooted dominant seventh as T by its root; the menu keeps that reading
    chord_menu=(MenuEntry("I7", "diatonic", "T", "blues-tonic seventh: the tonic with a flat seventh, stable",
                          "Electro swing"),),
    leading_tone_rises=False,            # the leading tone may stay, as the 7th of Imaj7
    seventh_falls=True,
    stress_on_beat=0.8,                  # pushes count as on the beat
    meters=frozenset({"4/4"}),
    bpm_range=(115, 130),                # house tempo; default 122 in the brief
    start_on_tonic=True,                 # vamps start on i
    section_bars_multiple=8,
    # ø7 (hdim7): +11, b13 from the research table (chord tones by quality); dim7: none
    extensions={"maj": (2, 9, 6), "dom": (2, 9), "m7": (2, 5), "m6": (2,), "hdim7": (5, 8)},
    role_needs_quality=True,
    blue_notes={"major": (3, 6, 10), "minor": (6,)},  # b3, b5, b7 over a major key; b5 in minor
    min_syllable_s=0.11,                 # a sixteenth at 130 bpm is 0.115 s: swing patter fits
    push_offsets=(1.0, 0.5),             # an eighth or a sixteenth before a beat
    max_push_share=0.3,                  # per song; rock corpus 0.228, with margin
    handbook=("How chords are built", "How chords resolve", "Electro-swing"),
)
STYLES = {s.name: s for s in (COMMON_PRACTICE, ELECTRO_SWING)}


def style_of(a: dict) -> Style:
    """The artifacts' style; an unknown name raises ValueError naming the known styles (get_style), in every
    validator, not a KeyError (validate_plan reports the same text as a violation)."""
    return get_style(a.get("style", COMMON_PRACTICE.name))


def get_style(name: str | None) -> Style:
    """The profile by name (None = common practice); an unknown name is a clear error, never a silent default."""
    name = name or COMMON_PRACTICE.name
    if name not in STYLES:
        raise ValueError(unknown_style(name))
    return STYLES[name]


def unknown_style(name) -> str:
    return f"unknown style {name!r}; known: {sorted(STYLES)}"

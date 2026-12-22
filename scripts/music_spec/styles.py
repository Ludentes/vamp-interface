"""Style knowledge shared by the staged composer and the scorers: the Style profiles and their registry.

Why a module of its own: staged.py (the stage validators), spec.py, score_spec.py, phrase_check.py and align.py
all apply the same style rules, and score_spec must not import staged. Each imports this module instead
(docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *Boundaries*).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .harmony import KINDS, MODES, NONCHORD_TYPES

@dataclass(frozen=True)
class Cadence:
    """A cadence as a pattern over chord readings (harmony.ChordReading) on harmonic arrival (composer-fundamentals
    design, *Cadences on harmonic arrival*). Pattern keys: `degree` (int), `function` (str), `kind` (str or
    frozenset), `quality` (frozenset of chord_quality classes), `quality_major` (used instead of `quality` in a key
    with a major third), `alteration` (int: the root's accidental against the key). `function` may be a frozenset.
    `approach` None: any chord (or none) before the arrival. `pre_approach`: the chord before the approach (two
    readings back on harmonic change, Progression.pre_approach), None = not checked (the ii of a ii–V–I)."""
    name: str
    approach: dict | None
    arrival: dict
    skeleton_degrees: frozenset   # scale degrees the skeleton may end on
    needs: str                    # plain-language description for violations
    pre_approach: dict | None = None

    def matches(self, approach, arrival, key, pre=None) -> bool:
        """Does (approach, arrival), as Progression.arrival gives them, fit this pattern in this key? `pre` is the
        reading before the approach (Progression.pre_approach), read only when the pattern has a pre_approach."""
        if not _fits(self.arrival, arrival, key):
            return False
        if self.approach is not None and (approach is None or not _fits(self.approach, approach, key)):
            return False
        return self.pre_approach is None or _fits(self.pre_approach, pre, key)

    def arrives(self, arrival, key) -> bool:
        """The arrival alone fits (the score's tonic and half-cadence tests)."""
        return _fits(self.arrival, arrival, key)


def _fits(pattern: dict, r, key) -> bool:
    if r is None:
        return False
    if "degree" in pattern and r.degree != pattern["degree"]:
        return False
    if "function" in pattern:
        f = pattern["function"]
        if r.function != f if isinstance(f, str) else r.function not in f:
            return False
    if "alteration" in pattern and r.alteration != pattern["alteration"]:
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
class SyncopationRules:
    """A style's tolerance for syncopation (composer-fundamentals design, *Syncopation tolerance per style*).
    push_offsets: eighths; a stressed syllable this far before a beat may be felt on it (meter.felt_position), () =
    no pushes. max_push_share: per song, pushed stressed syllables / all stressed syllables. named_patterns:
    (name, durations in eighths), e.g. ("tresillo", (3, 3, 2)): notes inside an occurrence starting on a beat are not
    charged. band: the share of held offbeat notes the syncopation score rewards (the inverted U of Witek 2014; the
    score falls outside it, not a gate). max_short_share: notes shorter than an eighth in a line. max_equal_run: equal
    note lengths in a row within a line (rated drafts rarely exceed 4). sixteenth_density: reserved band (None)."""
    push_offsets: tuple = ()
    max_push_share: float = 0.0
    named_patterns: tuple = ()
    band: tuple = (0.05, 0.3)
    max_short_share: float = 0.2
    max_equal_run: int = 4
    sixteenth_density: tuple | None = None


@dataclass(frozen=True)
class Template:
    """A song-form template (composer-fundamentals design, *Form templates*): bars per lyric line and the lines' melody
    groups for one chorus of the form (a plan repeats it); degrees: per bar, the Roman figures the bar's first chord
    may take (alternatives in one tuple), None = any; same_melody_new_chords: line pairs (positions in the chorus)
    that share a melody over different chords, lifting "chords must match" for them; section_keys: line positions
    whose section may change key, with the allowed key relative to the home key ("any", or a figure like "IV")."""
    name: str
    lines: tuple = ()
    groups: tuple = ()
    degrees: tuple | None = None
    same_melody_new_chords: tuple = ()
    section_keys: dict = field(default_factory=dict)


_I, _IV, _V = ("I7",), ("IV7",), ("V7",)
TEMPLATES = {
    "free": Template("free"),
    # the twelve-bar blues: I7 IV7 I7 I7 | IV7 IV7 I7 I7 | V7 IV7 I7 I7, quick-IV in bar 2 and the turnaround V7 in
    # bar 12 as variants; lines 1 and 2 share a melody over different chords (AAB)
    "twelve_bar_aab": Template("twelve_bar_aab", lines=(4, 4, 4), groups=("A", "A", "B"),
                               degrees=(_I, ("IV7", "I7"), _I, _I, _IV, _IV, _I, _I, _V, _IV, _I, ("I7", "V7")),
                               same_melody_new_chords=((0, 1),)),
    # the 32-bar song form: four 8-bar sections, the bridge (B) may change key
    "aaba_32": Template("aaba_32", lines=(8, 8, 8, 8), groups=("A", "A", "B", "A"), section_keys={2: "any"}),
    # a 16-bar vamp: A A B B, chords held across bars
    "vamp_16_aabb": Template("vamp_16_aabb", lines=(4, 4, 4, 4), groups=("A", "A", "B", "B")),
}
PHRASE_TYPES = ("period", "sentence")


@dataclass(frozen=True)
class Form:
    """A style's song-form allowances (composer-fundamentals design, *Triplets and pickups in the staged format*;
    *Form templates*, *Phrase types*, *Hypermeter*): pickups across lines, the bars a lyric line may take, the
    templates a plan may name (TEMPLATES), the phrase types a plan line may declare, and the hypermeter (2 or 4 bars:
    cadence arrivals fall in a group's last bar; None = not checked)."""
    pickups: bool = False
    bars_per_line: tuple = (1, 4)
    templates: frozenset = frozenset({"free"})
    phrase_types: frozenset = frozenset({"period"})
    hypermeter: int | None = None


@dataclass(frozen=True)
class HarmonicRhythm:
    """How often chords change (composer-fundamentals design, *Style as data*). per_bar: chords written in one bar
    (min, max; a bar's chords split it evenly; 0 = a bar may hold the previous chord). on_beats_only: every change
    falls on a beat (two chords split the bar in halves, today's format, which is always allowed). band: the score's
    band of changes per sung bar."""
    per_bar: tuple = (1, 2)
    on_beats_only: bool = True
    band: tuple = (0.5, 2.0)


@dataclass(frozen=True)
class VoiceLeading:
    """The surface's voice-leading duties. leading_tone_rises: into a tonic arrival; sevenths_fall: the seventh of a
    dominant-function dominant seventh falls by step; parallels: "report" (the held-out score only) or "forbid" (a
    surface violation, melody against bass at chord changes); nonchord_types: the harmony.nonchord_type types the
    melody may use; six_four_check: second-inversion triads must be cadential, passing or over a pedal."""
    leading_tone_rises: bool = True
    sevenths_fall: bool = True
    parallels: str = "report"
    nonchord_types: frozenset = frozenset(t for t in NONCHORD_TYPES if t != "unprepared")
    six_four_check: bool = True


@dataclass(frozen=True)
class Style:
    """Everything stylistic the validators use, so the stage order stays and the rules change per style.

    Pitch stays 12-tone MIDI everywhere; a microtonal style would need cents through spec, compose and render,
    which is deliberately out of scope (docs/research/2026-12-20-composing-process-handbook.md, *Styles*).
    """
    name: str
    cadences: dict             # name -> Cadence
    final: str                 # the cadence the song must end with
    closing: frozenset         # cadences that sound final (a comma mid-section must not get one)
    open_: frozenset           # cadences that leave a question (at least one line needs one)
    final_also: frozenset = frozenset()   # other cadences that may end the song (blues: a PC, a held I7)
    stable_extensions: tuple = ()   # intervals above the root sung as chord tones besides the chord's own
    skeleton_step_share: float = 0.75
    skeleton_max_leap: int = 9
    gap_fill_from: int = 7
    max_leap: int = 12
    max_range: int = 15
    stress_on_beat: float = 0.8
    handbook: tuple = field(default=("How chords are built", "How chords resolve"))
    # Fields added for the jazz profiles (electro-swing design, *Components*); each default reproduces the
    # common-practice behaviour that was hard-coded before.
    meters: frozenset = frozenset({"2/4", "3/4", "4/4", "6/8", "12/8"})   # plan: allowed meters (meter.Metre names)
    meter_groups: dict = field(default_factory=dict)  # plan: meter -> allowed beat groupings ("5/4": ("3+2",)),
    #                                                   each one meter.GROUPINGS lists; none = ungrouped only
    bpm_range: tuple = (50, 140)                 # plan: allowed tempo, inclusive
    start_on_tonic: bool = True                  # harmony: line 1 starts on the home chord
    section_bars_multiple: int = 1               # plan: the bars of each lyric section sum to a multiple of this
    extensions: dict = field(default_factory=dict)  # chord quality (chord_quality) -> intervals above the root
    #                                                 sung as chord tones besides the chord's own
    dominant_needs_seventh: bool = False         # harmony: a reading of dominant function must be a dominant seventh
    ii_predominant_qualities: tuple = ()         # harmony: when set, the ii is a predominant only in these qualities
    #                                              (V, vii° and other non-seventh dominants read as colour)
    blue_notes: dict = field(default_factory=dict)  # "major"/"minor" -> intervals above the tonic heard as colour
    min_syllable_s: float = 0.15                 # rhythm and score_spec gate G5: shortest sung syllable
    syncopation: SyncopationRules = SyncopationRules()   # pushes, named patterns, the score's band, rhythm caps
    form: Form = Form()                          # plan and rhythm: pickups, bars per line
    chord_menu: tuple = ()                       # MenuEntry overrides: these figures read as listed (harmony);
    #                                              never a limit on which chords a style uses (allowed_kinds is)
    # Style as data (composer-fundamentals design, *Style as data, form and the briefs slice*): each default
    # reproduces today's common-practice behaviour.
    modes: frozenset = frozenset({"major", "minor"})   # plan: the declared key's allowed modes (harmony.MODES)
    allowed_kinds: frozenset = frozenset(KINDS)  # harmony: the reading kinds the style uses (default: every kind)
    deceptive: bool = True                       # harmony: V7/x to the chord a step above x confirms an applied chord
    open_line_required: bool = True              # harmony: at least one line ends on an open_ cadence
    harmonic_rhythm: HarmonicRhythm = HarmonicRhythm()   # harmony validator and the score's band
    voice_leading: VoiceLeading = VoiceLeading()  # surface: tendency tones, parallels, non-chord types, six-four
    chord_scales: bool = False                   # surface and score: a chord-scale tension counts as stable
    texture: str = "nocturne"                    # renderer: accompaniment texture (accomp)
    feel: str = "straight"                       # renderer: straight, swing or shuffle
    default_riff: str | None = None              # renderer: the riff/ostinato figure (patterns.parse_riff) a
    #                                              texture with a riff part plays when the draft has no `riff:`
    outro: dict = field(default_factory=dict)    # renderer (score.build_song): key mode -> the two chords of the
    #                                              added outro bars, each (semitones above the tonic, quality
    #                                              suffix); none = IV - I (major, minor) or the tonic held (a mode)
    hold_mode: bool = False                      # harmony and surface: a declared mode is held (the chords' roots and
    #                                              thirds and the melody's notes on strong positions, weight >= 0.5,
    #                                              come from the key's collection; weak passing notes stay free)
    refrain_shares_music: bool = False           # plan: lines with identical text share one melody letter (a refrain)
    menu_in_brief: bool = True                   # the brief prints the chord menu with its explanations
    #                                              (electro: False, its brief names the menu's dominants on the
    #                                              "also dominants" line, kept word for word since Task 8)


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


# Cadence patterns (Task 8). Common practice's dominant is the chord on degree 5 (today's roles: only V and V7 approach
# a cadence, any quality); a tritone substitute or backdoor dominant is no V there.
_CP_DOMINANT = {"function": "D", "degree": 5}
_TONIC = {"degree": 1, "function": "T"}            # a Picardy third is a tonic arrival too (kind picardy, function T)
COMMON_PRACTICE = Style(
    name="common_practice",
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
# a dominant is a seventh chord: V7, the tritone substitute bII7 or the backdoor bVII7 (chord_menu entries and
# dominant_needs_seventh)
_ES_DOMINANT = {"function": "D", "quality": frozenset({"dom"}),
                "kind": frozenset({"diatonic", "tritone_sub", "backdoor"})}
_ES_CLOSE = {"degree": 1, "function": "T", "quality": _ES_TONIC, "quality_major": _ES_TONIC_MAJOR}
ELECTRO_SWING = Style(
    name="electro_swing",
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
    # F10: the tonic-rooted dominant seventh is a stable tonic; bII7 (the tritone substitute) and bVII7 (the
    # backdoor dominant) are dominants wherever they go (F7: overrides, not a limit on which chords electro uses)
    chord_menu=(MenuEntry("I7", "diatonic", "T", "blues-tonic seventh: the tonic with a flat seventh, stable",
                          "Electro swing"),
                MenuEntry("bII7", "tritone_sub", "D", "the tritone substitute (subV7): a dominant a semitone above "
                          "the tonic", "Electro swing"),
                MenuEntry("bVII7", "backdoor", "D", "the backdoor dominant: a dominant seventh on the flat seventh "
                          "degree", "Electro swing")),
    dominant_needs_seventh=True,         # V7, not V
    ii_predominant_qualities=("m7", "hdim7", "m"),   # the ii is a predominant only as m7, ø7 or a minor triad
    # the leading tone may stay, as the 7th of Imaj7; the six-four check was common practice's only (by name)
    voice_leading=VoiceLeading(leading_tone_rises=False, sevenths_fall=True, six_four_check=False),
    texture="electro_swing",
    feel="straight",
    menu_in_brief=False,
    stress_on_beat=0.8,                  # pushes count as on the beat
    meters=frozenset({"4/4"}),
    bpm_range=(115, 130),                # house tempo; default 122 in the brief
    start_on_tonic=True,                 # vamps start on i
    section_bars_multiple=8,
    # ø7 (hdim7): +11, b13 from the research table (chord tones by quality); dim7: none
    extensions={"maj": (2, 9, 6), "dom": (2, 9), "m7": (2, 5), "m6": (2,), "hdim7": (5, 8)},
    blue_notes={"major": (3, 6, 10), "minor": (6,)},  # b3, b5, b7 over a major key; b5 in minor
    min_syllable_s=0.11,                 # a sixteenth at 130 bpm is 0.115 s: swing patter fits
    syncopation=SyncopationRules(push_offsets=(1.0, 0.5),   # an eighth or a sixteenth before a beat
                                 max_push_share=0.3),       # per song; rock corpus 0.228, with margin
    handbook=("How chords are built", "How chords resolve", "Electro-swing"),
)
# ---- the new profiles (composer-fundamentals design, *New profiles*; handbook sections Blues, Jazz standard and
# Modal soul-jazz; numbers from docs/research/sources/2026-12-21-jazz-style/report.md where it has them) --------------

# Blues: I7, IV7 and V7 are stable sevenths (the menu reads them diatonic, the voice leading frees their sevenths);
# a chord outside I7-IV7-V7 that reads applied, borrowed or chromatic is named (allowed_kinds).
_B_DOM = frozenset({"dom"})
_B_TONIC = {"degree": 1, "function": "T", "quality": frozenset({"dom", "maj"})}
BLUES = Style(
    name="blues",
    cadences={"PAC": Cadence("PAC", {"degree": 5, "function": "D", "quality": _B_DOM}, _B_TONIC,
                             frozenset({1, 3, 5}), "V7 then I7 (the turnaround's V7 to the home chord)"),
              "PC": Cadence("PC", {"degree": 4, "function": "S", "quality": _B_DOM}, _B_TONIC,
                            frozenset({1, 3, 5}), "IV7 then I7 (the blues line's return home)"),
              "HC": Cadence("HC", None, {"degree": 5, "function": "D"}, frozenset({2, 4, 5, 7}),
                            "the line to end on V7 (a turnaround into the next chorus)"),
              "I-held": Cadence("I-held", None, _B_TONIC, frozenset({1, 3, 5}),
                                "the line to end on I7 (held, as in the slow change's first four bars)")},
    # the plain blues ending (bars 10-12 IV7 I7 I7, no turnaround) is a PC or a held I7 (review fix round 1)
    final="PAC", final_also=frozenset({"PC", "I-held"}), closing=frozenset({"PAC", "PC", "I-held"}),
    open_=frozenset({"HC"}),
    chord_menu=(MenuEntry("I7", "diatonic", "T", "the home chord with a flat seventh: stable, its seventh need not "
                          "fall", "Blues"),
                MenuEntry("IV7", "diatonic", "S", "the four chord with a flat seventh: stable, lines 2 and the "
                          "quick change of bar 2", "Blues"),
                MenuEntry("V7", "diatonic", "D", "the five chord: bar 9, and the turnaround in bar 12", "Blues")),
    allowed_kinds=frozenset({"diatonic"}),
    deceptive=False,
    open_line_required=False,
    modes=frozenset({"major"}),
    voice_leading=VoiceLeading(leading_tone_rises=False, sevenths_fall=False),
    extensions={"dom": (2, 9)},          # 9 and 13 over the dominant-quality chords (report: chord tones by quality)
    blue_notes={"major": (3, 6, 10)},    # b3, b5, b7 over the major key
    meters=frozenset({"4/4"}),            # shuffle = 4/4 + the feel map; the texture is 4/4-only (backlog: 12/8)
    outro={"major": ((5, "7"), (0, "7"))},   # IV7 - I7: the boogie's b7 is the chords' own (final review I2)
    syncopation=SyncopationRules(push_offsets=(1.0,), max_push_share=0.3),   # pushes an eighth before the beat
    form=Form(templates=frozenset({"free", "twelve_bar_aab"})),
    feel="shuffle",
    texture="blues_shuffle",
    handbook=("How chords are built", "How chords resolve", "Blues"),
)

# Jazz standard: the whole chromatic vocabulary through the general rules; the menu explains the figures the brief
# prints (applied figures in it are permission only: harmony still checks their targets, spec *Order of reading*).
_J_DOMINANT = {"function": "D", "quality": frozenset({"dom"})}
_J_TONIC = {"degree": 1, "function": "T"}
JAZZ_STANDARD = Style(
    name="jazz_standard",
    cadences={"ii-V-I": Cadence("ii-V-I", _J_DOMINANT, _J_TONIC, frozenset({1, 3, 5}),
                                "ii7 (iiø7 in minor) then V7 (or subV7, bVII7) then I (Imaj7, I6; i, im6, im7)",
                                pre_approach={"function": "S"}),
              "PAC": Cadence("PAC", _J_DOMINANT, _J_TONIC, frozenset({1}), "V7 (or subV7, bVII7) then I"),
              "HC": Cadence("HC", None, _J_DOMINANT, frozenset({2, 5, 7}), "the line to end on V7"),
              "DC": Cadence("DC", _J_DOMINANT, {"degree": 6}, frozenset({1, 3, 6}), "V7 then vi (VI in minor)")},
    final="ii-V-I", closing=frozenset({"ii-V-I", "PAC"}), open_=frozenset({"HC", "DC"}),
    chord_menu=(MenuEntry("V7/x", "applied", "D", "applied dominant: the V7 of the chord it goes to; chains "
                          "(VI7 II7 V7 I) are allowed, each must reach its target", "Jazz standard"),
                MenuEntry("vii°7/x", "applied", "D", "applied diminished seventh: a half step below its target",
                          "Jazz standard"),
                MenuEntry("subV7", "tritone_sub", "D", "tritone substitute: a dominant seventh a half step above "
                          "the chord it goes to (Db7 to C)", "Jazz standard"),
                MenuEntry("subV7/x", "tritone_sub", "D", "tritone substitute of an applied dominant (Eb7 to Dm7)",
                          "Jazz standard"),
                MenuEntry("bVII7", "backdoor", "D", "the backdoor dominant: iv7 bVII7 I", "Jazz standard"),
                MenuEntry("iv", "mixture", "S", "borrowed from the parallel minor (iv, iv7, bVI, bVII, iiø7)",
                          "Jazz standard"),
                MenuEntry("bIIImaj7", "mixture", "colour", "a chromatic mediant borrowed from the parallel minor",
                          "Jazz standard"),
                MenuEntry("bII6", "neapolitan", "S", "the Neapolitan sixth: a predominant", "Jazz standard"),
                MenuEntry("Ger6", "aug6", "S", "an augmented sixth chord (It6, Fr6, Ger6): a predominant whose "
                          "sixth resolves outward to V", "Jazz standard")),
    allowed_kinds=frozenset(k for k in KINDS if k != "modal"),
    dominant_needs_seventh=True,         # V7, not V (report: role needs quality)
    ii_predominant_qualities=("m7", "hdim7", "m"),
    voice_leading=VoiceLeading(leading_tone_rises=False, sevenths_fall=True, six_four_check=False),
    chord_scales=True,                   # tensions of the chord's scale count as stable (ii7 Dorian, V7 Mixolydian)
    start_on_tonic=False,                # a standard may start on ii or an applied ii-V
    bpm_range=(55, 240),
    extensions={"maj": (2, 9, 6), "dom": (2, 9), "m7": (2, 5), "m6": (2,), "hdim7": (5, 8)},
    syncopation=SyncopationRules(push_offsets=(1.0, 0.5), max_push_share=0.3),
    form=Form(bars_per_line=(1, 8), templates=frozenset({"free", "aaba_32"})),
    meters=frozenset({"4/4"}),            # the jazz_swing texture is 4/4-only (backlog: 12/8 pattern textures)
    outro={"major": ((5, "maj7"), (0, "maj7")), "minor": ((5, "m7"), (0, "m6"))},   # sevenths, no plain triad
    feel="swing",
    texture="jazz_swing",
    handbook=("How chords are built", "How chords resolve", "Jazz standard"),
)

# Modal soul-jazz (Ruling: this descriptive name, no artist): a Dorian i7 vamp with held chords, mediant and
# half-step colour moves, modal cadences, even eighths with sixteenth anticipations.
_M_TONIC = {"degree": 1, "function": "T"}
MODAL_SOUL_JAZZ = Style(
    name="modal_soul_jazz",
    cadences={"IV7-i": Cadence("IV7-i", {"degree": 4, "alteration": 0, "quality": frozenset({"dom"})}, _M_TONIC,
                               frozenset({1, 3, 5}), "the Dorian IV7 then i"),
              "bVII-i": Cadence("bVII-i", {"degree": 7, "alteration": 0}, _M_TONIC, frozenset({1, 3, 5}),
                                "bVII (the mode's seventh-degree chord) then i"),
              "bVI7-i": Cadence("bVI7-i", {"degree": 6, "alteration": -1, "quality": frozenset({"dom"})}, _M_TONIC,
                                frozenset({1, 3, 5}), "bVI7 then i"),
              "i-held": Cadence("i-held", None, _M_TONIC, frozenset({1, 3, 5}),
                                "the line to end on i (held, or reached from any chord of the vamp)")},
    final="i-held", closing=frozenset({"i-held"}), open_=frozenset(),
    chord_menu=(MenuEntry("i7", "modal", "T", "the home chord, a minor seventh held as a vamp", "Modal soul-jazz"),
                MenuEntry("bVI7", "mediant", "colour", "a dominant seventh a major third below i: colour, no pull",
                          "Modal soul-jazz"),
                MenuEntry("VI7", "mediant", "colour", "a dominant seventh a minor third below i: colour",
                          "Modal soul-jazz"),
                MenuEntry("bII7", "tritone_sub", "colour", "a dominant seventh a half step above i: a half-step "
                          "slide, colour", "Modal soul-jazz")),
    allowed_kinds=frozenset({"modal", "mediant", "tritone_sub"}),   # + the kinds its menu names
    modes=frozenset({"dorian"}),
    # Dorian has no leading tone (its seventh degree is a whole step below the tonic), and the colour dominants
    # (bVI7, VI7, bII7, the Dorian IV7) do not pull: their sevenths may hold (review fix round 1)
    voice_leading=VoiceLeading(leading_tone_rises=False, sevenths_fall=False),
    open_line_required=False,
    harmonic_rhythm=HarmonicRhythm(per_bar=(0, 2)),   # a bar with no new chord holds the one before
    extensions={"m7": (2, 5, 9), "dom": (2, 9), "maj": (2, 9)},   # 9, 11 and the Dorian 6th over i7
    blue_notes={"minor": (6,)},          # the b5 of the minor-pentatonic blues scale
    syncopation=SyncopationRules(push_offsets=(0.5,), max_push_share=0.3, sixteenth_density=(0.1, 0.4)),
    hold_mode=True, refrain_shares_music=True,
    form=Form(templates=frozenset({"free", "vamp_16_aabb"})),
    meters=frozenset({"4/4"}),            # the soul_jazz_riff texture is 4/4-only (backlog: 12/8 pattern textures)
    outro={"dorian": ((0, "m7"), (0, "m7"))},   # the i7 vamp chord held: the mode's tonic is a seventh
    feel="straight",
    texture="soul_jazz_riff",
    # our own two-bar Dorian figure (not quoted from any record): root, fifth, octave, down the flat seventh, then
    # up from the minor third to the octave
    default_riff="1 - 5 8 - b7 5 4 | b3 - 4 5 - - b7 8",
    handbook=("How chords are built", "How chords resolve", "Modal soul-jazz"),
)

STYLES = {s.name: s for s in (COMMON_PRACTICE, ELECTRO_SWING, BLUES, JAZZ_STANDARD, MODAL_SOUL_JAZZ)}

KNOWN_MODES = MODES
KNOWN_TEXTURES = ("nocturne", "electro_swing", "blues_shuffle", "jazz_swing", "soul_jazz_riff")
KNOWN_FEELS = ("straight", "swing", "shuffle")
PARALLELS = ("report", "forbid")


def check_profile(st: Style) -> list[str]:
    """What is wrong with a profile's data, in plain language (empty: it loads). Names an unknown mode, cadence key,
    texture, feel, parallels rule or non-chord type, a chord-menu kind outside allowed_kinds, and a meter grouping
    meter.Metre does not accept."""
    out = []
    for m in sorted(st.modes - set(KNOWN_MODES)):
        out.append(f"{st.name}: unknown mode {m!r}; known: {list(KNOWN_MODES)}")
    for k in sorted(st.allowed_kinds - set(KINDS)):
        out.append(f"{st.name}: unknown chord kind {k!r} in allowed_kinds; known: {list(KINDS)}")
    for c in [st.final, *sorted(st.final_also), *sorted(st.closing), *sorted(st.open_)]:
        if c not in st.cadences:
            out.append(f"{st.name}: cadence {c!r} is not among its cadences {sorted(st.cadences)}")
    if st.texture not in KNOWN_TEXTURES:
        out.append(f"{st.name}: unknown texture {st.texture!r}; known: {list(KNOWN_TEXTURES)}")
    if st.feel not in KNOWN_FEELS:
        out.append(f"{st.name}: unknown feel {st.feel!r}; known: {list(KNOWN_FEELS)}")
    if st.voice_leading.parallels not in PARALLELS:
        out.append(f"{st.name}: parallels must be one of {list(PARALLELS)}, not {st.voice_leading.parallels!r}")
    for t in sorted(st.voice_leading.nonchord_types - set(NONCHORD_TYPES)):
        out.append(f"{st.name}: unknown non-chord type {t!r}; known: {list(NONCHORD_TYPES)}")
    for t in sorted(st.form.templates - set(TEMPLATES)):
        out.append(f"{st.name}: unknown template {t!r}; known: {sorted(TEMPLATES)}")
    for t in sorted(st.form.phrase_types - set(PHRASE_TYPES)):
        out.append(f"{st.name}: unknown phrase type {t!r}; known: {list(PHRASE_TYPES)}")
    if st.form.hypermeter not in (None, 2, 4):
        out.append(f"{st.name}: hypermeter must be 2, 4 or None, not {st.form.hypermeter!r}")
    for e in st.chord_menu:
        if e.kind not in st.allowed_kinds:
            out.append(f"{st.name}: chord menu entry {e.figure} reads as {e.kind!r}, outside its allowed_kinds")
    if st.default_riff is not None:
        from scripts.music_symbolic.patterns import parse_riff
        try:
            parse_riff(st.default_riff)
        except ValueError as e:
            out.append(f"{st.name}: default_riff does not parse ({e})")
    from scripts.music_symbolic.patterns import SUPPORTED_METERS
    if st.texture in SUPPORTED_METERS:
        bad = sorted(st.meters - set(SUPPORTED_METERS[st.texture]))
        if bad:
            out.append(f"{st.name}: texture {st.texture!r} cannot render meters {bad} "
                       f"(it renders {list(SUPPORTED_METERS[st.texture])})")
    if st.meter_groups:
        from .meter import Metre
        for ts, groups in sorted(st.meter_groups.items()):
            for g in groups:
                try:
                    Metre(ts, g)
                except ValueError as e:
                    out.append(f"{st.name}: meter {ts} grouping {g!r} is not accepted ({e})")
    return out


def _check_all() -> None:
    problems = [p for st in STYLES.values() for p in check_profile(st)]
    if problems:
        raise ValueError("style profiles do not load: " + "; ".join(problems))


_check_all()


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

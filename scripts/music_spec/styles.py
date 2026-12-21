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
    last: str                  # role of the line's last chord
    prev: str | None           # role of the chord before it (None: any)
    needs: str                 # plain-language description for violations
    skeleton_degrees: frozenset  # scale degrees the skeleton may end on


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

    def chord_tones(self, c) -> frozenset:
        return frozenset(c.pcs) | {(c.root + i) % 12 for i in self.stable_extensions}

    def role(self, c, tonic: int) -> str:
        return self.roles.get((c.root - tonic) % 12, "other")


COMMON_PRACTICE = Style(
    name="common_practice",
    roles={0: "T", 7: "D", 5: "PD", 2: "PD", 9: "TS", 8: "TS"},  # TS: tonic substitute (vi, or VI in minor)
    cadences={"PAC": Cadence("T", "D", "V (or V7) then I at the end of the line", frozenset({1})),
              "IAC": Cadence("T", "D", "V then I", frozenset({3, 5})),
              "HC": Cadence("D", None, "the line to end on V", frozenset({2, 5, 7})),
              "PC": Cadence("T", "PD", "IV then I", frozenset({1, 3, 5})),
              "DC": Cadence("TS", "D", "V then vi (VI in minor)", frozenset({1, 3, 6}))},
    final="PAC", closing=frozenset({"PAC"}), open_=frozenset({"HC", "DC"}))
STYLES = {s.name: s for s in (COMMON_PRACTICE,)}


def style_of(a: dict) -> Style:
    return STYLES[a.get("style", COMMON_PRACTICE.name)]

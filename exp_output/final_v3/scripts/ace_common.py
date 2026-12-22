"""Shared pieces of the final_v3 ACE drivers: songs, captions, lyric conversion, the duration rule.

Duration rule (v3): the 2026-12-21 rule (exp_output/ace_pauses/report.md, ace_aas/scripts/run_generation.py:
duration_rule) gave every sung line 2 bars of 4/4 at the caption's bpm plus an 8 s intro and a 6 s outro. The v3b
chorus has 4-syllable hook lines ("Umka, I'm here") that are sung in one bar, so counting them as 2 bars would
leave a bar of silence after each hook, which is the gap the rule exists to prevent. Here each line gets
`short_bars` bars when it has at most `short_max` syllables (counted from our marked lyric file, not from the
cleaned ACE text, so the count does not depend on vowel guessing), else `bars_per_line`. Section tags add nothing:
the earlier rule did not reserve time for interludes either, and the measured good renders had none.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
REPO = ARCH.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/music_pipeline_shard"))

from scripts.music_spec import ace_lyrics  # noqa: E402
from scripts.music_spec.lyrics import load_lyrics  # noqa: E402

import build_workflow as shard  # noqa: E402  read-only: the shard STYLE caption

SONGS = {f"{v}_{l}": {"version": v, "lang": l, "lyrics": f"data/song_spec/lyrics/umka.{v}.{l}.txt"}
         for v in ("v3", "v3b") for l in ("en", "ru")}

DRY = "dry close-mic female vocal, minimal reverb, intimate"
LOW = "low warm alto voice, chest register"
CAPTIONS = {  # verbatim from exp_output/ace_pauses/scripts/sweep5.sh where they exist
    "base": shard.STYLE,
    "dry": shard.STYLE.replace("intimate warm female vocal", DRY),
    "capA_dry": ("romantic era art song, Chopin nocturne style, solo grand piano, full rich piano texture from the "
                 f"first bar, strong confident vocal entry right at the start, no long intro, flowing arpeggiated "
                 f"left hand, ornamented melody, {DRY}, bright, wintry, New Year, 66 bpm"),
    "capB_dry": ("romantic art song, Chopin-inspired, grand piano with steady drums and bass throughout, full "
                 "arrangement from the first bar, strong vocal entry right at the start, no long intro, flowing "
                 f"arpeggiated piano, {DRY}, wintry, New Year, 66 bpm"),  # the drums option
}
CAPTIONS["dry_low"] = CAPTIONS["dry"].replace(DRY, f"{DRY}, {LOW}")
CAPTIONS["capA_dry_low"] = CAPTIONS["capA_dry"].replace(DRY, f"{DRY}, {LOW}")
# electro-swing (docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *Caption*): genre words only,
# no artist names; the bpm comes from the guide
CAPTIONS["electro_swing"] = ("electro swing, swing house, brass section, horn stabs, upright piano, vinyl crackle, "
                             "four on the floor, sidechain, 1920s jazz vocal, {bpm} bpm")

# fundamentals acceptance (2026-12-22): descriptive genre words, the capA_dry vocal wording (no reverb or ambience
# words beyond it), no artist names; the bpm comes from the guide
CAPTIONS["blues_shuffle"] = (f"slow blues shuffle in 4/4, piano, walking bass, brushed drums, {DRY}, {{bpm}} bpm")
CAPTIONS["jazz_swing"] = (f"medium swing jazz standard, walking bass, brushes, jazz piano, {DRY}, {{bpm}} bpm")
CAPTIONS["modal_soul_jazz"] = (f"1960s modal soul-jazz, Dorian piano riff, straight-eighth groove, {DRY}, {{bpm}} bpm")


def caption(name: str, bpm: float, meter: str | None = None) -> str:
    """The caption with the guide's bpm: a "{bpm}" placeholder, or the "66 bpm" of the nocturne-era captions; a meter
    other than 4/4 (the guide meta's "meter") appends its words, ", in 6/8" (ACE's time-signature field takes only
    2, 3, 4 or 6, so the words name the real meter)."""
    text = CAPTIONS[name].replace("{bpm}", f"{bpm:g}").replace("66 bpm", f"{bpm:g} bpm")
    return text if meter in (None, "4/4") else f"{text}, in {meter}"


def ace_lyrics_text(song: str, mode: str = "plain") -> str:
    return ace_lyrics.load_ace_lyrics(REPO / SONGS[song]["lyrics"], mode)


def line_bars(lyrics_path: str | Path, bars_per_line: int = 2, short_bars: int = 1, short_max: int = 5) -> list[int]:
    lyr = load_lyrics(lyrics_path)
    return [short_bars if len(lyr.line_syllables(i)) <= short_max else bars_per_line for i in range(len(lyr.lines))]


def duration_rule(lyrics_path: str | Path, bpm: float = 66, beats_per_bar: int = 4, intro_s: float = 8.0,
                  outro_s: float = 6.0, **kw) -> float:
    """Seconds for a plain-ACE render of this lyric file (module doc). Whole seconds, like the earlier rule."""
    bars = sum(line_bars(lyrics_path, **kw))
    return float(round(bars * beats_per_bar * 60.0 / bpm + intro_s + outro_s))

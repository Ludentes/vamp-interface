"""Run staged drafting with an LLM: plan -> harmony -> skeleton -> rhythm -> surface, each stage checked by
staged.py before the next, with up to N repair rounds per stage.

Each stage's brief is the matching section of docs/research/2026-12-20-composing-process-handbook.md (plus
its chord sections for harmony, skeleton and surface), so the handbook is the single source of the theory.
The LLM is Kimi through the kimi-delegate skill (read-only, blind: run in an empty directory, everything it
needs is in the prompt). Every prompt, answer and list of violations is kept under
exp_output/song_spec/staged/<name>/.

Usage:
    python -m scripts.music_spec.staged_run --lang en --name en_S1 [--idea "..."] [--rounds 3] [--style NAME]
        [--lyrics PATH] [--song "..."] [--drafts-dir DIR] [--out-dir DIR] [--reuse ARTIFACTS.json]
Writes data/song_spec/drafts/staged/<name>.lead (+ .abc, .lyrics.json) when every stage passes.
--lyrics defaults to data/song_spec/lyrics/umka.<lang>.txt; --song replaces the one-sentence song description.
--reuse takes another draft's artifacts.json (e.g. the same song in the other language): each stage that passes this
draft's checks is kept without asking the model; the first one that fails is sent back as a previous answer with its
violations ("change as little as possible"), so the two languages share as much melody as their stresses allow.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from . import staged
from .compose import build
from .meter import METER_ORDER

REPO = staged.REPO
HANDBOOK = REPO / "docs/research/2026-12-20-composing-process-handbook.md"
OUT = REPO / "exp_output/song_spec/staged"
DRAFTS = REPO / "data/song_spec/drafts/staged"
KD = Path(os.environ.get("KIMI_DELEGATE_DIR", Path.home() / ".claude/plugins/cache/opcheese-skills/kimi-delegation/"
                                              "1.3.2/skills/delegating-to-kimi"))
MODEL = "kimi-for-coding/k3.1-pro"  # the office key first (spend order); override with KIMI_DELEGATE_MODEL
SONG = ("Verse 1 and chorus of a New Year song about Dasha, a CMS developer, in the style of a Chopin nocturne for "
        "intimate female voice and solo piano.")
# the default one-sentence song description per style (--song replaces it); common practice keeps SONG
SONGS = {"common_practice": SONG,
         "electro_swing": ("Verse 1 and chorus of a New Year song about Dasha, a CMS developer, as an electro-swing "
                           "dance track: a swing-era female jazz vocal over a four-on-the-floor beat, "
                           "a house bass line, brass and piano stabs."),
         # the style slice's acceptance songs: about Umka only (composer-fundamentals design, *Acceptance songs*)
         "blues": ("A twelve-bar blues about Umka, the polar bear cub, waiting on the ice for the sun to come back: "
                   "a shuffle for a warm female voice, piano and bass."),
         "jazz_standard": ("A 32-bar AABA song about Umka, the polar bear cub, looking at the stars from the ice, "
                           "the bridge in a new key: a medium swing for female voice and piano trio."),
         "modal_soul_jazz": ("A 16-bar Dorian vamp about Umka, the polar bear cub, walking the night ice: a soul-jazz "
                             "groove with a repeating piano riff, even eighths and a female voice.")}


def song_for(style: str) -> str:
    """The default song description for a style: an electro-swing brief must not describe a nocturne (review,
    Low). A style without its own entry gets a neutral one that names the style instead of the nocturne."""
    if style in SONGS:
        return SONGS[style]
    return ("Verse 1 and chorus of a New Year song about Dasha, a CMS developer, in the "
            f"{style.replace('_', ' ')} style, for female voice.")
FORMATS = {
    "plan": '{"meter": <meter>, "key": <key>, "bpm": <{bpm}>, "climax_line": <line number from 1>, '
            '"lines": [{"bars": <1-4>, "group": <letter>}, ...]}  (one entry per lyric line; meter one of {meters}; '
            "key like Eb, F#, Cm or Bbm, chosen for the song's character, not copied from any "
            "example; group a capital letter, primed (A') for the same melody with a different last bar)",
    "harmony": '{"lines": [{"chords": "Eb Cm | Ab Bb7", "cadence": "HC"}, ...]}  (bars separated by |, one or two '
               "chords per bar; chords may be triads, sevenths or extended (G9, G13, Cadd9, C6/9, Cmaj9, G7b9, G13sus4, "
               "slash chords like C/E); cadence one of {cadences})",
    "skeleton": '{"lines": [{"notes": "G4 Ab4 | F4 D4"}, ...]}  (one structural note per chord, same bar layout '
                "as the chords; pitch names like Eb4, F#5)",
    "rhythm": '{"lines": [{"rhythm": "~1 1 2 2 | 3 1 4"}, ...]}  (durations in eighths, multiples of 0.25; one '
              'plain number per syllable in order; "~n" a rest; "_n" a melisma slot that continues the previous '
              "syllable on a new pitch; | is optional and only for reading; each line lasts exactly its bars)",
    "surface": '{"lines": [{"pitches": "Bb4 C5 Eb5 D5 ..."}, ...]}  (one pitch per syllable or melisma slot of the '
               "rhythm, in order; rests take no pitch)",
}
STAGE_SECTION = {"plan": "Stage 1", "harmony": "Stage 2", "skeleton": "Stage 3", "rhythm": "Stage 4",
                 "surface": "Stage 5"}


def handbook_sections(stage: str, style: staged.Style) -> str:
    """The stage's own section; for harmony, skeleton and surface also the style's chord sections; and a style's
    own sections (those beyond the common-practice ones, e.g. *Electro-swing*) for every stage."""
    text = HANDBOOK.read_text(encoding="utf-8")
    parts = re.split(r"\n(?=## )", text)
    common = staged.COMMON_PRACTICE.handbook
    own = [h for h in style.handbook if h not in common]
    want = [STAGE_SECTION[stage]] + ([h for h in style.handbook if h in common]
                                     if stage in ("harmony", "skeleton", "surface") else []) + own
    return "\n\n".join(p.strip() for p in parts if any(p.startswith(f"## {w}") for w in want))


def facts_table(lines: list[staged.Line]) -> str:
    rows = []
    for l in lines:
        words, cur = [], []
        for k, t in enumerate(l.tokens):
            if cur and l.word[k] != l.word[k - 1]:
                words.append("-".join(cur))
                cur = []
            cur.append(t.upper() if l.stressed[k] else t)
        words.append("-".join(cur))
        rows.append(f"line {l.index + 1} [{l.section}] {len(l.tokens)} syllables, pattern {l.pattern}, ends "
                    f"'{l.end_punct or 'none'}': {' '.join(words)}")
    pairs = [(i + 1, j + 1) for i, j in staged.similar_lines(lines) if lines[i].section == lines[j].section]
    return ("\n".join(rows) + "\n(UPPER CASE = stressed syllable; x = unstressed, / = stressed; hyphens join the "
            "syllables of one word; a lower-case monosyllable is an unstressed function word.)\n"
            f"Lines with matching syllable patterns (each shares a melody with at least one of its partners): "
            f"{pairs or 'none'}")


def limits(st: staged.Style) -> str:
    return (f"- cadences: " + "; ".join(f"{k} = {c.needs}, skeleton ends on degree {sorted(c.skeleton_degrees)}"
                                         for k, c in sorted(st.cadences.items()))
            + (f"\n- the song ends with {_finals(st)}; at least one line ends {' or '.join(sorted(st.open_))}"
               if st.open_line_required else f"\n- the song ends with {_finals(st)}; no line needs to end open")
            + f"\n- skeleton: at least {st.skeleton_step_share:.0%} of moves by step or third, no leap over "
            f"{st.skeleton_max_leap} semitones"
            + f"\n- rhythm: at least {st.stress_on_beat:.0%} of stressed syllables on beats, at most "
            f"{st.syncopation.max_short_share:.0%} of notes shorter than an eighth, at most {st.syncopation.max_equal_run} notes of the same "
            "length in a row (a rest ends a run); each chord's skeleton note is sung at the chord or within a beat of it "
            "(at most a quarter of them may be missed, never the last chord's), and the line's last note is the last "
            "skeleton note"
            + f"\n- surface: leaps of {st.gap_fill_from}+ semitones are followed by a step back, no leap over "
            f"{st.max_leap}, whole range at most {st.max_range} semitones"
            + (f"\n- also chord tones: intervals {list(st.stable_extensions)} above the root" if st.stable_extensions else "")
            + ("\n- the leading tone rises to the tonic at V-I" if st.voice_leading.leading_tone_rises else "")
            + ("\n- the seventh of a V7 in the melody falls by step" if st.voice_leading.sevenths_fall else "")
            + style_limits(st))


def style_limits(st: staged.Style) -> str:
    """The limits a style sets beyond common practice; empty for common practice (its brief is unchanged)."""
    cp, out = staged.COMMON_PRACTICE, []
    if st.meters != cp.meters or st.bpm_range != cp.bpm_range:
        out.append(f"plan: meter {' or '.join(m for m in METER_ORDER if m in st.meters)}, "
                   f"{st.bpm_range[0]:g}-{st.bpm_range[1]:g} bpm")
    if st.section_bars_multiple > 1:
        out.append(f"plan: the bars of each lyric section add up to a multiple of {st.section_bars_multiple}")
    if st.hold_mode:
        out.append("harmony and surface: the declared mode is held: every chord's root and third, and every melody "
                   "note on a beat or stronger position, belong to the key's own scale (in F dorian: no Db, Gb, F# "
                   "or A natural there; a colour dominant a step or third outside the mode is not used); a chromatic "
                   "passing note is fine on an offbeat")
    if st.refrain_shares_music:
        out.append("plan: lines with the same words (a refrain) take the same melody letter, unprimed, so the "
                   "refrain sings the same notes and rhythm in every section")
    if not st.start_on_tonic:
        out.append("harmony: line 1 may start away from the home chord")
    if st.dominant_needs_seventh:
        out.append("harmony: a dominant is a seventh chord (V7, not V); the ii is a predominant only as m7, ø7 "
                   "or a minor triad")
    extra = [e.figure for e in st.chord_menu if e.function == "D" and e not in cp.chord_menu]
    if extra:
        out.append("harmony: also dominants: " + ", ".join(extra))
    tonic_arrivals = [c for c in st.cadences.values() if c.arrival.get("degree") == 1]
    if any(c.arrival.get("quality") for c in tonic_arrivals):
        def qualities(c, minor):
            """The chord qualities a cadence's arrival may have in a key of this mode (None: any)."""
            if not minor and "quality_major" in c.arrival:
                return c.arrival["quality_major"]
            return c.arrival.get("quality")

        def quals(minor):
            return ", ".join(sorted({q for c in tonic_arrivals if qualities(c, minor) for q in qualities(c, minor)}))
        major, minor = quals(False), quals(True)
        out.append("harmony: a closing cadence ends on a stable tonic form: "
                   + (f"{major} (chord quality)" if major == minor else
                      f"in a major key {major}; in a minor key {minor} (chord quality)"))
    if st.extensions:
        names = {1: "b9", 2: "9", 3: "#9", 5: "11", 6: "#11", 8: "b13", 9: "13 (6)"}
        out.append("chord tones besides the chord's own, by quality: " + "; ".join(
            f"{q}: {', '.join(names.get(i, str(i)) for i in iv)}" for q, iv in st.extensions.items()))
    if st.blue_notes:
        names = {3: "b3", 6: "b5", 10: "b7"}
        out.append("blue notes (colour over tonic or dominant chords, passing by step elsewhere): "
                   + "; ".join(f"{mode} key {', '.join(names.get(i, str(i)) for i in iv)}"
                               for mode, iv in st.blue_notes.items()))
    if st.syncopation.push_offsets:
        out.append(f"rhythm: pushes: a stressed syllable {' or '.join(f'{d:g}' for d in st.syncopation.push_offsets)} "
                   "eighth(s) before a beat, held over it (the next syllable not on that beat), counts as on the "
                   f"beat and is sung against the chord on that beat; at most {st.syncopation.max_push_share:.0%} of the "
                   "song's stressed syllables pushed")
    if st.min_syllable_s != cp.min_syllable_s:
        out.append(f"rhythm: a sung syllable lasts at least {st.min_syllable_s:g} s")
    out += _style_data_limits(st)
    return "".join("\n- " + x for x in out)


def _finals(st: staged.Style) -> str:
    """The cadence that ends the song, and the others the style accepts there (blues: `PAC (or PC, I-held)`)."""
    return st.final + (f" (or {', '.join(sorted(st.final_also))})" if st.final_also else "")


def _stable_sevenths(st: staged.Style) -> str:
    """The menu's own dominant-seventh figures (not applied ones), for the stable-sevenths line: `(I7, IV7, V7)`."""
    figs = [e.figure for e in st.chord_menu if re.fullmatch(r"[b#]?[IV]+7", e.figure)]
    return f" ({', '.join(figs)})" if figs else ""


def _style_data_limits(st: staged.Style) -> list[str]:
    """The style-as-data fields (composer-fundamentals design, *The brief prints the menu*): modes, the chord menu with
    its explanations, the chord kinds, harmonic rhythm, form templates and phrase types, rhythm devices (named
    patterns, triplets, pickups, sixteenths) and voice-leading changes. Each line only when the style differs from
    common practice, so common practice's brief stays empty and electro-swing's word for word."""
    from .styles import KINDS, TEMPLATES
    cp, out = staged.COMMON_PRACTICE, []
    if st.modes != cp.modes or (st.menu_in_brief and st.chord_menu):   # every style with a printed menu names
        out.append("plan: the key's mode: " + ", ".join(sorted(st.modes))   # its modes (electro's brief is frozen)
                   + (" (write the key as a tonic and a mode, e.g. F dorian)"
                      if st.modes - {"major", "minor"} else ""))
    if st.form.templates != cp.form.templates:
        for name in sorted(st.form.templates - {"free"}):
            t = TEMPLATES[name]
            line = (f'plan: form template {name} (name it in the plan: "template": "{name}"): {len(t.lines)} lines '
                    f"of {', '.join(str(b) for b in t.lines)} bars, melody groups {' '.join(t.groups)}")
            if t.degrees:
                line += "; chords by bar: " + " | ".join("/".join(d) for d in t.degrees)
            for a_, b_ in t.same_melody_new_chords:
                line += f"; lines {a_ + 1} and {b_ + 1} sing the same melody over different chords"
            for pos, k in sorted(t.section_keys.items()):
                line += f"; line {pos + 1} may change key ({k}; declare it on that line, then return home)"
            out.append(line)
    if st.form.phrase_types != cp.form.phrase_types:
        out.append("plan: a line may declare its phrase: " + ", ".join(
            {"period": "\"phrase\": \"period\" (this line and the next: A then A')",
             "sentence": "\"phrase\": \"sentence\" (three lines of 1 + 1 + 2 bars: a a' b)"}[x]
            for x in sorted(st.form.phrase_types)))
    if st.form.hypermeter:
        out.append(f"plan: cadences arrive in the last bar of each {st.form.hypermeter}-bar group")
    if st.menu_in_brief and st.chord_menu:
        out.append("harmony: the style's chords (Roman figures in the local key; an applied figure still needs its "
                   "target): " + "; ".join(f"{e.figure} = {e.explain}" for e in st.chord_menu))
    if st.allowed_kinds != frozenset(KINDS):
        out.append("harmony: chord kinds used: " + ", ".join(k for k in KINDS if k in st.allowed_kinds)
                   + "; a chord read as another kind is named")
    if not st.deceptive:
        out.append("harmony: no deceptive resolutions (an applied chord goes to its own target)")
    hr = st.harmonic_rhythm
    if hr.per_bar != cp.harmonic_rhythm.per_bar:
        lo, hi = hr.per_bar
        out.append(f"harmony: {lo}-{hi} chords per bar" + (" (an empty bar, like \"Fm7 | | Bb7\", holds the chord "
                                                          "before it)" if lo == 0 else ""))
    if st.chord_scales:
        out.append("surface: the chord's scale counts: its tensions (9, 11, 13 that are not avoid notes) are stable "
                   "like chord tones (ii7 Dorian, V7 Mixolydian, Imaj7 Ionian)")
    vl = st.voice_leading
    if vl.parallels == "forbid":
        out.append("surface: no parallel fifths or octaves between melody and bass at chord changes")
    if vl.nonchord_types != cp.voice_leading.nonchord_types:
        out.append("surface: non-chord tones allowed: " + ", ".join(sorted(vl.nonchord_types)))
    if not vl.sevenths_fall and cp.voice_leading.sevenths_fall:
        out.append(f"surface: dominant sevenths are stable here{_stable_sevenths(st)}: their sevenths need not "
                   "fall")
    sr = st.syncopation
    if sr.named_patterns:
        out.append("rhythm: named patterns (not counted as syncopation when they start on a beat): " + "; ".join(
            f"{name} ({' + '.join(f'{d:g}' for d in durs)} eighths)" for name, durs in sr.named_patterns))
    if st.feel in ("swing", "shuffle"):
        out.append(f"rhythm: {st.feel} feel: eighths are written straight and played long-short; triplets "
                   "(2/3, 4/3 eighths) fit the feel")
    if sr.sixteenth_density is not None:
        lo, hi = sr.sixteenth_density
        out.append(f"rhythm: sixteenth anticipations: {lo:.0%}-{hi:.0%} of notes start on a sixteenth between "
                   "eighths (scored, not a check)")
    if st.form.pickups:
        out.append('rhythm: a line may open with a pickup ("pickup: 2 | ..."), sung in the previous line\'s '
                   "closing rest")
    return out


def prompt(stage: str, lines, artifacts: dict, lang: str, idea: str, retry: tuple[str, list[str]] | None,
           stalled: str = "", song: str | None = None) -> str:
    earlier = staged.STAGES[:staged.STAGES.index(stage)]
    done = {k: artifacts[k] for k in earlier if k in artifacts}
    st = staged.style_of(artifacts)
    song = song if song is not None else song_for(st.name)
    p = [f"You are a composer working stage by stage. Stage now: {stage.upper()}. Do only this stage.",
         f"The song: {song} Language of the lyrics: {lang}. {('Character for this draft: ' + idea) if idea else ''}",
         "Everything you need is in this message; do not read files.",
         "LYRIC LINES (numbered from 1, as in every check message):\n" + facts_table(lines),
         "LIMITS OF THIS STYLE (" + st.name + "; these numbers override any in the theory text):\n" + limits(st),
         "EARLIER STAGES (fixed, build on them):\n" + (json.dumps(done, ensure_ascii=False, indent=1) if done else "none"),
         "THEORY AND RULES FOR THIS STAGE (from our composing handbook; the checks listed are enforced by a "
         "program, so satisfy them exactly, then make it musical within them):\n" + handbook_sections(stage, st),
         "OUTPUT: one ```json block with exactly this shape, nothing after it:\n"
         + FORMATS[stage].replace("{cadences}", " ".join(sorted(st.cadences)))
         .replace("{bpm}", f"{st.bpm_range[0]:g}-{st.bpm_range[1]:g}")
         .replace("{meters}", " ".join(m for m in METER_ORDER if m in st.meters))]
    if stalled:
        p.append("A PREVIOUS DRAFT OF THIS SONG STALLED LATER ON, because of choices made at this stage. Plan so "
                 "that it cannot happen again:\n" + stalled)
    if retry:
        p.append("YOUR PREVIOUS ANSWER FAILED THESE CHECKS. Fix every one, change as little else as possible:\n- "
                 + "\n- ".join(retry[1]) + "\nPrevious answer:\n" + retry[0])
    return "\n\n".join(p)


def ask_kimi(text: str, log: Path) -> str:
    with tempfile.TemporaryDirectory() as blind:
        env = {**os.environ, "KIMI_DELEGATE_MODEL": os.environ.get("KIMI_DELEGATE_MODEL", MODEL)}
        r = subprocess.run([str(KD / "scripts/kimi-delegate"), "--via", "kimi", "--final-only", "--cwd", blind,
                            "--", text], capture_output=True, text=True, timeout=1800, env=env)
    log.with_suffix(".stderr.txt").write_text(r.stderr, encoding="utf-8")
    if r.returncode == 75:
        raise QuotaExhausted("Kimi quota exhausted (exit 75): stop, move to the next budget")
    if r.returncode != 0:
        raise RuntimeError(f"kimi-delegate exited {r.returncode}: {r.stderr[-500:]}")
    return r.stdout


class QuotaExhausted(Exception):
    pass


def parse_json(answer: str) -> dict:
    """The last fenced block that parses as a JSON object; else the outermost {...} in the text."""
    for block in reversed(re.findall(r"```[A-Za-z]*\s*(.*?)```", answer, re.S)):
        try:
            out = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(out, dict):
            return out
    i, j = answer.find("{"), answer.rfind("}")
    return json.loads(answer[i:j + 1] if 0 <= i < j else answer)


def lyrics_ref(lyrics: str | Path | None, lang: str) -> str:
    """The lyric path as the lead sheet records it: repo-relative when inside the repo (compose and spec resolve it
    against the repo), else absolute. None = the default umka.<lang>.txt."""
    if lyrics is None:
        return f"data/song_spec/lyrics/umka.{lang}.txt"
    p = Path(lyrics)
    p = p if p.is_absolute() else (Path.cwd() / p)
    p = p.resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def run(lang: str, name: str, idea: str, rounds: int, ask=ask_kimi, style: str = "common_practice",
        restarts: int = 1, lyrics: str | Path | None = None, song: str | None = None, drafts_dir: Path | None = None,
        out_dir: Path | None = None, reuse: dict | None = None) -> dict:
    """Stage by stage with repair rounds; if a later stage stalls, start again from the plan (at most
    `restarts` times) with the stall's violations, since the cause is usually an earlier choice.
    `reuse`: another draft's artifacts; its stages are tried first (first run only, see the module doc)."""
    lyr_rel = lyrics_ref(lyrics, lang)
    lines = staged.facts(REPO / lyr_rel)
    out = (out_dir or OUT) / name
    out.mkdir(parents=True, exist_ok=True)
    log = {"name": name, "lang": lang, "idea": idea, "style": style, "lyrics": lyr_rel, "stages": {}}
    stalled = ""
    for run_no in range(restarts + 1):
        artifacts: dict = {"style": staged.STYLES[style].name}
        tag = "" if run_no == 0 else f"r{run_no}_"
        failed = None
        for stage in staged.STAGES:
            retry = None
            if reuse and run_no == 0 and stage in reuse:
                try:
                    rv = staged.VALIDATORS[stage](lines, {**artifacts, stage: reuse[stage]})
                except Exception as e:  # the reused stage does not even fit this lyric: a violation like any other
                    rv = [f"could not check the reused answer: {type(e).__name__}: {e}"]
                log.setdefault("reuse", {})[stage] = len(rv)
                print(f"{name} {stage} reuse: {len(rv)} violations", flush=True)
                if not rv:
                    artifacts[stage] = reuse[stage]
                    continue
                retry = ("```json\n" + json.dumps(reuse[stage], ensure_ascii=False) + "\n```", rv)
            for attempt in range(1, rounds + 1):
                base = out / f"{tag}{stage}_{attempt}"
                text = prompt(stage, lines, artifacts, lang, idea, retry, stalled if stage == "plan" else "", song)
                base.with_suffix(".prompt.txt").write_text(text, encoding="utf-8")
                t0 = time.time()
                try:
                    answer = ask(text, base)
                except QuotaExhausted:
                    log["failed_at"], log["quota"] = stage, True
                    (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
                    raise
                except Exception as e:  # kimi-delegate failure or timeout: keep the log, then stop
                    log["failed_at"], log["error"] = stage, f"{type(e).__name__}: {e}"
                    (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
                    raise
                base.with_suffix(".answer.txt").write_text(answer, encoding="utf-8")
                try:
                    candidate = parse_json(answer)
                    violations = staged.VALIDATORS[stage](lines, {**artifacts, stage: candidate})
                except Exception as e:  # unparsable or malformed: a violation like any other
                    violations = [f"could not read the answer: {type(e).__name__}: {e}"]
                if not violations:
                    artifacts[stage] = candidate
                base.with_suffix(".violations.json").write_text(json.dumps(violations, ensure_ascii=False, indent=1),
                                                                encoding="utf-8")
                log["stages"].setdefault(tag + stage, []).append(
                    {"attempt": attempt, "seconds": round(time.time() - t0), "violations": len(violations)})
                print(f"{name} {tag}{stage} attempt {attempt}: {len(violations)} violations", flush=True)
                if not violations:
                    break
                retry = (answer[-6000:], violations)
            else:
                failed = (stage, violations)
                break
        (out / f"{tag}artifacts.json").write_text(json.dumps(artifacts, ensure_ascii=False, indent=1), encoding="utf-8")
        if not failed:
            break
        log.setdefault("stalls", []).append({"stage": failed[0], "violations": failed[1]})
        stalled = f"it stalled at the {failed[0]} stage with:\n- " + "\n- ".join(failed[1]) + \
            "\nThe plan it was built on:\n" + json.dumps(artifacts.get("plan"), ensure_ascii=False)
    else:
        log["failed_at"] = failed[0]
        (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        return log
    (out / "artifacts.json").write_text(json.dumps(artifacts, ensure_ascii=False, indent=1), encoding="utf-8")
    drafts = drafts_dir or DRAFTS
    drafts.mkdir(parents=True, exist_ok=True)
    lead = drafts / f"{name}.lead"
    lead.write_text(staged.assemble(lines, artifacts, lyr_rel, name), encoding="utf-8")
    abc, side = build(lead.read_text(encoding="utf-8"))
    side["written_by"] = f"{os.environ.get('KIMI_DELEGATE_MODEL', MODEL)}, staged drafting (scripts/music_spec/staged_run.py)"
    lead.with_suffix(".abc").write_text(abc, encoding="utf-8")
    lead.with_suffix(".lyrics.json").write_text(json.dumps(side, ensure_ascii=False, indent=1), encoding="utf-8")
    log["lead"] = lyrics_ref(lead, lang)
    (out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    return log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["en", "ru"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--idea", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--style", default="common_practice", choices=sorted(staged.STYLES))
    ap.add_argument("--lyrics", default=None, help="lyric file (default data/song_spec/lyrics/umka.<lang>.txt)")
    ap.add_argument("--song", default=None, help="one-sentence description of the song for the prompt "
                                                "(default: the style's own, see SONGS)")
    ap.add_argument("--drafts-dir", type=Path, default=None, help=f"where the lead goes (default {DRAFTS})")
    ap.add_argument("--out-dir", type=Path, default=None, help=f"prompt/answer log root (default {OUT})")
    ap.add_argument("--reuse", type=Path, default=None, help="artifacts.json of another draft to start from")
    a = ap.parse_args(argv)
    if a.lyrics is not None and not (REPO / lyrics_ref(a.lyrics, a.lang)).is_file():
        ap.error(f"--lyrics {a.lyrics}: no such file")
    reuse = json.loads(a.reuse.read_text(encoding="utf-8")) if a.reuse else None
    try:
        log = run(a.lang, a.name, a.idea, a.rounds, style=a.style, lyrics=a.lyrics, song=a.song,
                  drafts_dir=a.drafts_dir, out_dir=a.out_dir, reuse=reuse)
    except QuotaExhausted as e:
        print(e)
        return 75
    print(json.dumps(log, indent=1))
    return 0 if "lead" in log else 1


if __name__ == "__main__":
    raise SystemExit(main())

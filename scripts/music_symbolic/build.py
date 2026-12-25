"""Symbolic route, production build: song spec draft -> mastered song (FLAC + MP3 + stems) + QC.

    uv run --no-project --with music21 --with numpy --with pronouncing --with miditoolkit --with mido \
        --with librosa --with soundfile --with pedalboard --with pyloudnorm --with scipy --with faster-whisper \
        python -m scripts.music_symbolic.build DRAFT.abc --out exp_output/music_symbolic/<name>/ [--from STAGE]

Stages, each writing its artifacts and <out>/logs/<stage>.json:
  score    spec -> song form, transposition, words, MusicXML, piano score (deterministic accompaniment)
  perform  Pianist Transformer (its own venv, CPU) -> performed piano, its tempo map
  tempo    shared tempo map (rescaled, phrase-level rubato) -> piano.mid, vocal MIDI
  vocal    OpenUtau headless + CHiAKi: phoneme pass, stress overrides, render
  piano    sfizz + Salamander
  mix      vocal chain, piano, reverb, balance, master -14 LUFS / -1 dBTP; FLAC, MP3, stems
  qc       Whisper WER per line, gated clicks, onset sync, true peak, LUFS -> qc.json (non-zero exit on failure)
CPU only: CUDA_VISIBLE_DEVICES is cleared for every child process.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGES = ["score", "perform", "tempo", "vocal", "piano", "mix", "qc"]

PT_ROOT = Path(os.environ.get("PT_ROOT", "/home/newub/w/pianist-transformer"))
DOTNET = Path(os.environ.get("DOTNET_ROOT", "/home/newub/w/dotnet/sdk"))
OU_DATA = Path(os.environ.get("OU_XDG_DATA", "/home/newub/w/openutau/xdg-data"))
OU_CACHE = Path("/home/newub/w/openutau/xdg-cache")
OU_ARTIFACTS = Path("/home/newub/w/openutau/harness-artifacts-symbolic")
OU_DLL = OU_ARTIFACTS / "bin/OuHeadless/release/OuHeadless.dll"
CHIAKI = OU_DATA / "OpenUtau/Singers/Chiaki"
SFIZZ = Path("/home/newub/w/sfizz/build/clients/sfizz_render")
SALAMANDER = Path("/home/newub/w/salamander/sfz/Salamander Grand Piano V3.sfz")
PHONEMIZER = {"ru": "OpenUtau.Core.DiffSinger.DiffSingerRussianPhonemizer",
              "en": "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer"}
SR = 44100


def child_env() -> dict:
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "DOTNET_ROOT": str(DOTNET), "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
                "DOTNET_NOLOGO": "1", "XDG_DATA_HOME": str(OU_DATA), "XDG_CACHE_HOME": str(OU_CACHE)})
    env["PATH"] = f"{DOTNET}:{env.get('PATH', '')}"
    return env


def run(cmd, log_path: Path, **kw) -> subprocess.CompletedProcess:
    t0 = time.time()
    with open(log_path, "w") as fh:
        r = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, env=child_env(), **kw)
    if r.returncode != 0:
        tail = log_path.read_text(errors="replace")[-3000:]
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}) after {time.time() - t0:.0f}s; log {log_path}:\n{tail}")
    return r


class Ctx:
    def __init__(self, draft: Path, out: Path, args):
        self.draft, self.out, self.args = draft, out, args
        for d in ("logs", "score", "midi", "openutau", "audio", "final"):
            (out / d).mkdir(parents=True, exist_ok=True)
        for d in ("audio", "final"):
            (out / d / ".gitignore").write_text("*.wav\n*.flac\n*.mp3\n*.ogg\n")
        self._song = None
        self._straight = None

    @property
    def song(self):
        """The song as every stage renders it: for a pattern-engine texture (patterns.TEXTURES) the vocal and the
        instrumental melody already carry the style's feel (feel.apply_song), so the vocal MIDI, the piano and QC
        all swing alike, a resumed build too; other textures are left exactly as built."""
        if self._song is None:
            from scripts.music_spec.spec import load_draft
            from scripts.music_symbolic.score import build_song
            semis, rule = self.resolve_key()
            self._straight = build_song(load_draft(self.draft), breaths=not self.args.no_breaths,
                                        transpose=semis, tessitura=self.tessitura(), accomp_rule=rule)
            self._song = self._straight
            if pattern_texture(self._straight.spec.style):
                from scripts.music_symbolic import feel
                self._song = feel.apply_song(self.feel(), self._straight)
        return self._song

    def feel(self):
        """The style's feel, or the one --feel asks for. A resumed build keeps the feel its score was made with."""
        from scripts.music_symbolic import feel
        if self._straight is None:
            self.song
        natural = feel.feel_for(self._straight.spec.style)
        log = self.out / "logs" / "score.json"
        wanted = getattr(self.args, "feel", None)
        if getattr(self.args, "from_stage", None) != "score" and log.exists():
            logged = json.loads(log.read_text())["feel"]
            if wanted not in (None, logged):
                raise ValueError(f"resume: --feel {wanted}, the score stage used {logged}; rerun from score")
            wanted = logged
        return natural if wanted in (None, natural.kind) else feel.Feel(wanted)

    @property
    def straight_song(self):
        """The song as written (before the feel): the pattern engine renders against it."""
        self.song
        return self._straight

    def tessitura(self):
        """The --tessitura flag as build_song takes it; "default" (or absent) = TESSITURA_MEDIAN."""
        from scripts.music_symbolic.score import TESSITURA_MEDIAN
        tess = getattr(self.args, "tessitura", None)
        if tess in (None, "default"):
            return TESSITURA_MEDIAN
        return None if tess == "none" else int(tess)

    def resolve_key(self) -> tuple[int | None, str | None]:
        """(transpose, accompaniment rule) for build_song. A fresh build (--from score, or no score log yet) takes
        them from the flags. A resumed build reuses what the score stage logged, so the vocal, the piano MIDI and QC
        stay in the key the score was made in; a --transpose or --tessitura flag that resolves to another key, or an
        --accomp-rule that differs, raises instead of silently re-keying the song (review of 33f720f)."""
        score_log = self.out / "logs" / "score.json"
        transpose = getattr(self.args, "transpose", None)
        rule = getattr(self.args, "accomp_rule", None)
        rule = None if rule in (None, "auto") else rule
        if getattr(self.args, "from_stage", None) == "score" or not score_log.exists():
            return transpose, rule
        form = json.loads(score_log.read_text())["form"]
        logged = form["transpose_semitones"]
        flagged_tess = getattr(self.args, "tessitura", None) not in (None, "default")
        if transpose is not None or flagged_tess:
            from scripts.music_spec.spec import load_draft
            from scripts.music_symbolic.score import choose_transpose
            want = transpose if transpose is not None else choose_transpose(
                [n.pitch for n in load_draft(self.draft).notes], target_median=self.tessitura())
            if want != logged:
                raise ValueError(f"resume: the flags give a transposition of {want}, the score stage used {logged} "
                                 f"({score_log}); rerun from score or drop the flag")
        logged_rule = form.get("accomp_rule")
        if rule is not None and logged_rule is not None and rule != logged_rule:
            raise ValueError(f"resume: --accomp-rule {rule}, the score stage used {logged_rule}")
        return logged, rule or logged_rule

    def log(self, stage: str, data: dict) -> None:
        (self.out / "logs" / f"{stage}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str))

    def read_log(self, stage: str) -> dict:
        return json.loads((self.out / "logs" / f"{stage}.json").read_text())


def pattern_texture(style: str) -> str | None:
    """The style's texture when the pattern engine renders it, else None (nocturne, electro_swing, or a style whose
    texture is built nowhere: stage_score raises for that one)."""
    from scripts.music_symbolic import accomp, patterns
    try:
        t = accomp.texture_for(style)
    except ValueError:
        return None
    return t if t in patterns.TEXTURES else None


# textures whose score MIDI is the performance: no Pianist Transformer, a flat tempo, no pedal
from scripts.music_symbolic.patterns import TEXTURES as _PATTERN_TEXTURES  # noqa: E402

DRY_TEXTURES = ("electro_swing", *_PATTERN_TEXTURES)


# ---------------------------------------------------------------- stage a: score
def score_meter(spec) -> list:
    """score.json "meter": [[bar start q, "6/8", groups or None]] at the first bar and every bar whose meter or
    grouping changes (read by guide.py for the bar length and ACE's time signature)."""
    out = []
    for start, _, _ in spec.bars:
        m = spec.metre_at(start)
        if not out or out[-1][1:] != [m.ts, m.groups]:
            out.append([start, m.ts, m.groups])
    return out


def stage_score(ctx: Ctx) -> dict:
    from scripts.music_symbolic import accomp, feel, lines, midi_io, patterns
    from scripts.music_symbolic.score import write_musicxml
    song = ctx.song
    xml = ctx.out / "score" / f"{ctx.draft.stem}.musicxml"
    problems, readings = write_musicxml(song, xml)
    if problems:
        raise RuntimeError(f"MusicXML round trip: {problems}")
    texture = accomp.texture_for(song.spec.style)   # the draft's style picks the texture; unknown -> ValueError
    hits = []
    fl = ctx.feel()
    if texture in patterns.TEXTURES:
        # rendered straight against the written song, then the feel on every part and hit (the vocal already has it)
        straight = ctx.straight_song
        notes, phits = patterns.render(straight, texture)
        rules = patterns.check_rules(straight, notes, phits, texture)
        broken = patterns.rules_broken(rules)
        bars, bpm = song.spec.bars, song.spec.bpm
        band = feel.parts_feel(fl)                  # the vocal alone is laid back (feel.VOCAL_LAID_BACK_MS)
        notes = feel.apply_notes(band, notes, bars, bpm)
        phits = feel.apply_hits(band, phits, bars, bpm)
        rules["feel_ratio"] = feel.resolved(fl, bpm).ratio
        rules["vocal_laid_back_ms"] = fl.laid_back_ms
        pedal = []
        hits = phits
    elif texture == "electro_swing":
        notes = accomp.electro_swing(song)
        pedal = []                                     # dry stabs: no pedal
        hits = accomp.drum_hits(song)
        rules = accomp.check_rules_electro(song, notes, hits)
        broken = accomp.rules_broken_electro(rules)
    else:
        notes = accomp.accompaniment(song)
        pedal = accomp.pedal_events(song)
        rules = accomp.check_rules(song, notes)
        broken = accomp.rules_broken(rules)
    midi_io.write_score_midi(notes, pedal, song.spec.bpm, ctx.out / "midi" / "piano_score.mid", bars=song.spec.bars)
    if broken:
        raise RuntimeError(f"accompaniment rules broken ({broken}): {rules}")
    data = {
        "draft": str(ctx.draft), "lang": song.lang, "bpm": song.spec.bpm, "form": song.form,
        "style": song.spec.style, "texture": texture, "feel": fl.kind,
        "drums": [{"onset_q": h.onset_q, "kind": h.kind, "vel": h.vel} if isinstance(h, patterns.DrumHit)
                  else {"onset_q": h[0], "kind": h[1]} for h in hits],
        "chords": [(c.time, c.symbol) for c in song.chords], "meter": score_meter(song.spec),
        "vocal": [{"onset_q": v.onset, "dur_q": v.dur, "pitch": v.pitch, "kind": v.kind, "word": v.word,
                   "line": v.line, "syllable": v.syllable, "lyric": v.lyric} for v in song.vocal],
        "words": [{"i": w.index, "text": w.text, "marked": w.marked, "stress": w.stress, "line": w.line,
                   "notes": w.notes} for w in song.words],
        "line_spans_q": song.line_spans, "rh_melody": song.rh_melody,
        "accompaniment": [{"onset_q": n.onset, "pitch": n.pitch, "dur_q": n.dur, "vel": n.vel, "hand": n.hand,
                           "role": n.role} for n in notes],
        "accompaniment_rules": rules, "musicxml": str(xml), "musicxml_roundtrip_problems": problems,
        "roundtrip_readings": readings,
    }
    data["line_rule"] = lines.report(song.vocal, song.spec.bpm)
    for w in data["line_rule"]["warnings"]:
        print(f"[score] WARNING {w}", flush=True)
    ctx.log("score", data)
    # the *_blocked counts are reported, not gated (a rule with no clear place under the melody): first in the
    # result, so the console line (cut at 600 characters) shows them (final re-review N2)
    blocked = {k: v for k, v in rules.items() if k.endswith("_blocked")}
    return {"blocked": blocked, "form": song.form, "rules": rules}


# ---------------------------------------------------------------- stage b: performance
def texture(ctx: Ctx) -> str:
    """The accompaniment texture the score stage used (builds made before textures existed: nocturne)."""
    return ctx.read_log("score").get("texture", "nocturne")


def stage_perform(ctx: Ctx) -> dict:
    if texture(ctx) in DRY_TEXTURES:
        # a groove goes straight to MIDI: no Pianist Transformer (it would humanize the grid, the feel and the
        # drums' alignment, and add pedal)
        import shutil
        shutil.copyfile(ctx.out / "midi" / "piano_score.mid", ctx.out / "midi" / "piano_mapped.mid")
        data = {"skipped": f"{texture(ctx)} texture: the score MIDI is the performance (flat tempo, no pedal)"}
        ctx.log("perform", data)
        return data
    py = PT_ROOT / ".venv/bin/python"
    run([py, "-I", REPO / "scripts/music_symbolic/pt_perform.py", ctx.out / "midi" / "piano_score.mid",
         ctx.out / "midi", "--seed", str(ctx.args.seed)], ctx.out / "logs" / "perform.stdout.log")
    data = json.loads((ctx.out / "midi" / "perform_log.json").read_text())
    ctx.log("perform", data)
    return data


# ---------------------------------------------------------------- tempo: shared map + MIDI files
def stage_tempo(ctx: Ctx) -> dict:
    from scripts.music_symbolic import midi_io, tempo
    song = ctx.song
    bpm, end_q = song.spec.bpm, song.end_q
    raw = midi_io.read_tempos(ctx.out / "midi" / "piano_mapped.mid")
    raw_scaled, factor = tempo.rescale(raw, end_q, bpm)
    line_ends = []
    for li in range(len(song.line_spans)):
        last = max((v for v in song.vocal if v.line == li), key=lambda v: v.onset)
        line_ends.append(last.onset + min(1.0, last.dur))
    bar_len = song.spec.bars[-1][1]
    final_from = end_q - 2 * bar_len
    variants = {
        "flat": [(0.0, float(bpm))],
        "raw_rescaled": raw_scaled,
        "per_beat": tempo.per_beat(raw, end_q, bpm),
        "phrase": tempo.shape(raw, end_q, bpm, line_ends, final_from),
    }
    m = {k: tempo.metrics(v, end_q, bpm, line_ends, final_from_q=final_from) for k, v in variants.items()}
    choice = ctx.args.tempo
    electro = texture(ctx) in DRY_TEXTURES      # electro and the pattern-engine textures: a flat groove
    if electro:
        choice = "flat"                       # a dance groove keeps a flat tempo; the flag is overridden and logged
    tempos = variants[choice]
    pq = midi_io.pedal_quality(ctx.out / "midi" / "piano_mapped.mid", [c.time for c in song.chords])
    use_pt_pedal = (pq["clean_fraction"] or 0) >= 0.9
    pedal = None
    if electro:
        pedal = []
    elif not use_pt_pedal:
        from scripts.music_symbolic.accomp import pedal_events
        pedal = pedal_events(song)
    midi_io.write_piano(ctx.out / "midi" / "piano_mapped.mid", tempos, ctx.out / "midi" / "piano.mid", pedal)
    f = tempo.q_to_sec_fn(tempos)
    data = {"choice": choice, "pt_global_factor": factor, "metrics": m, "line_ends_q": line_ends,
            "final_rit_from_q": final_from, "tempo_map": tempos, "variants": {k: v for k, v in variants.items()},
            "pt_pedal": pq, "pedal": f"none ({texture(ctx)})" if electro else
            "pianist-transformer" if use_pt_pedal else "deterministic (chord changes)",
            "tempo_flag": ctx.args.tempo,
            "duration_s": f(end_q), "params": {"RUBATO_MAX": tempo.RUBATO_MAX, "LINE_RIT": tempo.LINE_RIT,
                                               "FINAL_RIT": tempo.FINAL_RIT, "SMOOTH_BEATS": tempo.SMOOTH_BEATS}}
    ctx.log("tempo", data)
    return {"choice": choice, "metrics": m[choice], "pedal": data["pedal"], "pt_pedal": pq}


def tempo_fn(ctx: Ctx):
    from scripts.music_symbolic import tempo
    return tempo.q_to_sec_fn([tuple(x) for x in ctx.read_log("tempo")["tempo_map"]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="from_stage", default="score", choices=STAGES)
    ap.add_argument("--to", dest="to_stage", default="qc", choices=STAGES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tempo", default="phrase", choices=["flat", "raw_rescaled", "per_beat", "phrase"])
    ap.add_argument("--no-breaths", action="store_true")
    ap.add_argument("--transpose", type=int, default=None, help="override the range rule (semitones)")
    ap.add_argument("--tessitura", default=None,
                    help="target median MIDI pitch for the transposition rule (default: score.TESSITURA_MEDIAN); "
                         "'none' = smallest shift that fits (the v1 rule). A resumed build keeps its logged key")
    ap.add_argument("--accomp-rule", default="auto", choices=["auto", "v1", "v2"],
                    help="left-hand voicing: v1 = the pre-tessitura window, v2 = the narrow-window ladder; "
                         "auto = v1 with --tessitura none, else v2")
    ap.add_argument("--feel", default=None, choices=["straight"],
                    help="play a swinging style without its swing (default: the style's own feel)")
    ap.add_argument("--vocal-over-piano-lu", type=float, default=None)
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--reverb", default="plate", choices=["plate", "freeverb"])
    ap.add_argument("--voice-config", default=None,
                    help="VoiceSettings JSON (scripts/music_symbolic/voice.py), or 'v1' for the pre-study render")
    a = ap.parse_args(argv)
    ctx = Ctx(Path(a.draft), Path(a.out), a)
    from scripts.music_symbolic import stages_audio
    funcs = {"score": stage_score, "perform": stage_perform, "tempo": stage_tempo,
             "vocal": stages_audio.stage_vocal, "piano": stages_audio.stage_piano, "mix": stages_audio.stage_mix,
             "qc": stages_audio.stage_qc}
    i0, i1 = STAGES.index(a.from_stage), STAGES.index(a.to_stage)
    rc = 0
    for st in STAGES[i0:i1 + 1]:
        t0 = time.time()
        res = funcs[st](ctx)
        print(f"[{st}] {time.time() - t0:.1f}s {json.dumps(res, ensure_ascii=False, default=str)[:600]}", flush=True)
        if st == "qc" and not res.get("pass", False):
            rc = 2
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

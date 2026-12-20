"""Cross-check the port against the original ReLyMe English scorer (muzic relyme/score, commit 2b87396).

1. `fixture`: run the original get_pitch_score / get_rhythm_score / get_structure_score on its own test file
   (score/testmid/en/tele-en) and run the port's rule functions on the same notes, lyrics, syllables and labels.
2. `drafts`: export our melisma-free English drafts to the original's input format (.mid with one lyric event per
   word, punctuation appended; .syl; .strct) and compare contour, aux, key, mr, bp.
Run from a scratch dir (the original writes ./strct_temp):
  cd $SCRATCH && uv run --no-project --with miditoolkit --with icecream --with spacy --with phonemizer \
    --with pypinyin --with dtw --with numpy --with pronouncing --with "en_core_web_sm @ <wheel url>" \
    python -I $REPO/exp_output/song_spec/relyme/probes/original_vs_port.py fixture|drafts
"""
import contextlib
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
ORIG = Path.home() / "w/telemelody/muzic/relyme/score"
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(ORIG))

import miditoolkit  # noqa: E402
from miditoolkit.midi.containers import Instrument, Lyric, Note  # noqa: E402

from scripts.music_spec import relyme_score as R  # noqa: E402



def original(prefix: str) -> dict:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import score_en
        from SongWrapper import Song
        song = Song(prefix, lang="en")
        pitch, _ = score_en.get_pitch_score(song)
        rhythm, _ = score_en.get_rhythm_score(song)
        out = {"contour": pitch[0], "sw": rhythm[0], "ps": rhythm[1],
               "aux_mask": [bool(x) for x in song.aux_mask], "key_mask": list(song.key_mask), "pos": song.pos}
        try:
            st, _ = score_en.get_structure_score(song)
            out.update(pd=float(st[0]), dd=float(st[1]), md=float(st[2]))
        except Exception as e:  # noqa: BLE001
            out["structure_error"] = repr(e)
    return out


def port_from_midi(prefix: str, tagger) -> R.RSong:
    """Build the port's song from the original's input files: notes 1:1 with syllables (as ReLyMe assumes)."""
    midi = miditoolkit.MidiFile(f"{prefix}.mid")
    notes = midi.instruments[0].notes
    lyr = midi.lyrics
    syl = open(f"{prefix}.syl").read().split()
    syl = [s for s in syl if s != "[sep]"]
    words_syl = []
    for s in syl:
        if s.startswith("@@") and words_syl:
            words_syl[-1].append(s)
        else:
            words_syl.append([s])
    strct = open(f"{prefix}.strct").read().split()
    words, syls, raw = [], [], []
    k = 0
    line = 0
    for wi, (l, ws) in enumerate(zip(lyr, words_syl)):
        text = l.text
        mark = text[-1] if text[-1] in ",.?" else ""
        w = R.RWord(text.rstrip(",.?").lower(), line, [], mark)
        raw.append(R._W([text.rstrip(",.?")], mark, line))
        for j, s in enumerate(ws):
            n = notes[k]
            syls.append(R.RSyl(s, wi, line, [R.RNote(n.start, n.end, n.pitch)], j > 0,
                               (n.start // 480) % 4 not in (1, 3)))
            w.syls.append(k)
            k += 1
        words.append(w)
        if mark in (",", "."):
            line += 1
    song = R.RSong(Path(prefix).name, "en", words, syls, [""] * (line + 1), beat_ticks=[480] * len(syls))
    R.tag_words(song, raw, tagger)
    labels = {}
    song.phrases = [(labels.setdefault(strct[li], len(labels)), [wi for wi, w in enumerate(words) if w.line == li])
                    for li in range(min(line, len(strct)))]
    return song


def port_scores(song: R.RSong) -> dict:
    c, _ = R.contour(song)
    aux, key, _, _ = R.strong_weak(song)
    mr, bp, _, _ = R.pauses(song)
    st = R.structure(song) or {}
    return {"contour": c, "sw": 0.5 * aux + 0.5 * key, "ps": 0.5 * mr + 0.5 * bp, "aux": aux, "key": key,
            "mr": mr, "bp": bp, "pd": st.get("pd"), "dd": st.get("dd"), "md": st.get("md"),
            "aux_mask": [song.words[s.word].aux for s in song.syls],
            "key_mask": [song.words[s.word].keyword for s in song.syls], "keywords": song.keywords}


def export_draft(abc: Path, outdir: Path, tagger) -> tuple[str, R.RSong]:
    """Write <name>.mid/.syl/.strct for the original scorer from one of our drafts (one note per syllable)."""
    from scripts.music_spec.spec import load_draft
    spec = load_draft(abc)
    side = json.loads(abc.with_suffix(".lyrics.json").read_text())
    text = (REPO / side["lyrics"]).read_text()
    song = R.from_spec(spec, text, tagger)
    midi = miditoolkit.MidiFile(ticks_per_beat=480)
    inst = Instrument(program=0, is_drum=False, name="melody")
    midi.instruments.append(inst)
    for s in song.syls:
        for n in s.notes:
            inst.notes.append(Note(velocity=100, pitch=n.pitch, start=n.start, end=n.end))
    midi.lyrics = [Lyric(text=w.text + w.mark, time=song.syls[w.syls[0]].notes[0].start) for w in song.words]
    prefix = outdir / f"{abc.parent.name}_{abc.stem}"
    midi.dump(f"{prefix}.mid")
    syl = []
    for w in song.words:
        syl += [("@@" if j else "") + song.syls[k].text for j, k in enumerate(w.syls)]
        if w.mark:
            syl.append("[sep]")
    Path(f"{prefix}.syl").write_text(" ".join(syl))
    # one label per punctuation phrase ('.' or ','), each unique: structure is not compared on drafts
    n = sum(1 for w in song.words if w.mark in (",", "."))
    Path(f"{prefix}.strct").write_text(" ".join(f"p{i}" for i in range(n)))
    return str(prefix), song


def main():
    mode = sys.argv[1]
    tagger = R.spacy_tagger("en")
    if mode == "fixture":
        prefix = str(ORIG / "testmid/en/tele-en")
        o = original(prefix)
        p = port_scores(port_from_midi(prefix, tagger))
        print(json.dumps({"original": o, "port": p}, indent=1))
        return
    out = Path.cwd() / "relyme_export"
    out.mkdir(exist_ok=True)
    rows = []
    for abc in sorted((REPO / "data/song_spec/drafts").glob("*/en_*.abc")):
        side = json.loads(abc.with_suffix(".lyrics.json").read_text())
        if any("_" in ln.split() for ln in side["lines"]):
            continue  # melismas: the original zips per-note positions with per-syllable masks
        try:
            prefix, song = export_draft(abc, out, tagger)
        except ValueError as e:
            rows.append({"draft": str(abc), "error": repr(e)})
            continue
        o = original(prefix)
        p = port_scores(song)
        rows.append({"draft": str(abc.relative_to(REPO)),
                     **{f"orig_{k}": o[k] for k in ("contour", "sw", "ps")},
                     **{f"port_{k}": p[k] for k in ("contour", "sw", "ps")},
                     "aux_mask_diff": sum(a != b for a, b in zip(o["aux_mask"], p["aux_mask"])),
                     "key_mask_diff": sum((a > -1) != b for a, b in zip(o["key_mask"], p["key_mask"])),
                     "n_syl": len(p["aux_mask"]), "orig_n_mask": len(o["aux_mask"])})
    print(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

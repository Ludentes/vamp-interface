"""No-push twin build (weak-beat A/B, Kirill 2026-12-21; backlog "Is the electro-swing run a fair weak-beat test?").

Runs scripts.music_symbolic.build unchanged on the draft, except that load_draft is wrapped so every pushed syllable
(check_draft.py's push list: a stressed syllable starting before its felt beat and held over it) starts ON its felt
beat instead: onset -> felt beat, duration shortened by the same amount, so pitch and note end are unchanged. Nothing
else in the spec changes. The breath rule (score.build_vocal) then sees the eighth of rest the move opens; a
phrase-initial push keeps its breath, which moves with it. A word-internal push (the syllable continues a
word, e.g. "out-SIDE") cannot leave a rest inside the word, so there the previous note is held over the freed eighth. The draft file itself is untouched.

Usage: python build_nopush.py DRAFT_NAME [build.py arguments...]
  e.g. build_nopush.py es_en_a1 exp_output/.../drafts/es_en_a1.abc --out BUILD --tessitura 67 --from score --to tempo
The accompaniment (bass, stabs) is computed on the pushed song, so it is identical to the pushed build's.
Writes BUILD/logs/nopush.json (the moved notes).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scripts.music_spec.spec as S  # noqa: E402
from check_draft import check  # noqa: E402

name, argv = sys.argv[1], sys.argv[2:]
pushes = check(name)["pushes"]["list"]
_orig = S.load_draft
moved = []


def load_draft(*a, **k):
    spec = _orig(*a, **k)
    if Path(a[0]).stem != name:
        return spec
    done = []
    for p in pushes:
        on, felt = p["onset_q"], p["felt_q"]
        hit = [n for n in spec.notes if abs(n.onset - on) < 1e-6 and n.token not in ("", "_")]
        assert len(hit) == 1, f"push {p['text']} at q{on}: {len(hit)} notes"
        n = hit[0]
        d = felt - on
        assert 0 < d < n.dur, f"push {p['text']} at q{on} is not held over its beat"
        n.onset, n.dur = felt, n.dur - d
        held = None
        sy = spec.lyrics.syllables
        i = p["syllable"]
        if i > 0 and sy[i - 1].word == sy[i].word:
            # word-internal push (e.g. "out-SIDE"): a rest inside a word is not singable (OpenUtau errors on an
            # extender after a rest), so the previous syllable's last note is held over the freed eighth instead
            prev = [m for m in spec.notes if m is not n and abs(m.onset + m.dur - on) < 1e-6]
            assert len(prev) == 1, f"push {p['text']}: no single note ends at q{on}"
            prev[0].dur += d
            held = {"pitch": prev[0].pitch, "onset_q": prev[0].onset, "dur_q": prev[0].dur}
        done.append({"text": p["text"], "line": p["line"], "from_q": on, "to_q": felt, "dur_q": n.dur, "pitch": n.pitch,
                     "previous_note_held": held})
    spec.notes.sort(key=lambda n: n.onset)
    if not moved:
        moved.extend(done)
    return spec


S.load_draft = load_draft
from scripts.music_symbolic import accomp, build, score  # noqa: E402

# Same accompaniment as the pushed build: the electro texture voices its "and of 2 / and of 4" stabs against the
# melody sounding at that moment (octave lift, clash rule), so moving a push changes those voicings. The twin's
# texture is therefore computed on the pushed song (same draft, unmodified, same transposition); drums are on beats.
_es = accomp.electro_swing


def electro_swing_pushed(song):
    pushed = score.build_song(_orig(argv[0]), transpose=song.form["transpose_semitones"],
                              accomp_rule=song.form.get("accomp_rule"))
    return _es(pushed)


accomp.electro_swing = electro_swing_pushed

rc = build.main(argv)
out = Path(argv[argv.index("--out") + 1])
(out / "logs").mkdir(parents=True, exist_ok=True)
(out / "logs/nopush.json").write_text(json.dumps({"draft": name, "moved": moved, "n": len(moved)}, indent=1,
                                                 ensure_ascii=False))
sys.exit(rc)

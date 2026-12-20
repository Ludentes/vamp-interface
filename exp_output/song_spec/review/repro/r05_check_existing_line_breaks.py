# Shows: whether the existing author and YuE2 sidecars put line breaks where the lyric file does (G1 does not check this).
import sys, json, glob; sys.path.insert(0, ".")
from scripts.music_spec.spec import load_draft, syllable_tokens
for p in sorted(glob.glob("data/song_spec/drafts/*/*.abc")) + ["data/song_spec/reference/silent_night.abc"]:
    s = load_draft(p)
    if not s.lyrics or not s.notes or not s.notes[0].token:
        print(p, "unaligned"); continue
    toks = syllable_tokens(s)
    if len(toks) != len(s.lyrics.syllables):
        print(p, "count mismatch"); continue
    bad = [(i, t[1].line, syl.line) for i, (t, syl) in enumerate(zip(toks, s.lyrics.syllables)) if t[1].line != syl.line]
    print(p, "OK" if not bad else f"{len(bad)} syllables on a different line than the lyrics, first: {bad[:3]}")

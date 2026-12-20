"""Probe: which chord symbols the harmony stage can read (spec.QUALITY_INTERVALS), and which chords the
'seventh falls' rule applies to. Relevant to the Style-profile claim that a jazz profile is 'a new profile':
9th/11th/13th, add9, altered dominants and 'maj' spellings are unreadable, and the seventh rule only fires on
quality '7' (not 7sus4, 9, 13). Also: roles ignore chord quality (Gm counts as the dominant in a PAC, Cm as the
home chord of C major) and slash chords count as root-position cadences."""
from _common import staged, lyric, good

for sym in ["G7", "Cmaj7", "Dm7", "G9", "G13", "G7b9", "Cadd9", "C6/9", "Dm9", "CM7", "Cmaj", "Bø7", "Bm7b5", "G7sus4", "C/E"]:
    try:
        c = staged.parse_chord(0.0, sym)
        print(f"{sym:7} ok  quality={c.quality!r} pcs={sorted(c.pcs)}")
    except Exception as e:
        print(f"{sym:7} UNREADABLE ({type(e).__name__}: {e})")

L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
for chords in ["C F | Gm C", "C F | G/D C/G", "Cm F | G C"]:
    a = good()
    a["harmony"]["lines"][1]["chords"] = chords
    a["harmony"]["lines"][0]["chords"] = chords.rsplit(" ", 1)[0] if chords.count(" ") > 2 else "C F | G"
    print(f"PAC as {chords!r} in C major ->", staged.validate_harmony(L, a) or "accepted")

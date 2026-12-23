"""The English twin of jazz_ru_v6: the Russian song's own stage tables (plan, chords, skeleton, rhythm, pitches), read from
jazz_rewrite/jazz_ru_v6[_square].stages.json, with English words. Nothing musical is written here, so it cannot drift.
First gate: every line has the Russian line's syllables and stresses; then the staged validators.
Usage (repo root): .venv-music/bin/python -m exp_output.fundamentals_acceptance.jazz_en.build_song_en VERSION [square]
VERSION: v1 reads umka_jazz_en_v1.en.txt and writes jazz_en_v1[_square].lead + .stages.json
Exit: 0 clean, 1 built with violations, 2 nothing built (syllable counts differ)"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.music_spec import staged as S  # noqa: E402

ver, SQ = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "square"
RU = HERE.parent / "jazz_rewrite"
REL = f"exp_output/fundamentals_acceptance/jazz_en/umka_jazz_en_{ver}.en.txt"
tail = "_square" if SQ else ""
NAME = f"jazz_en_{ver}{tail}"
lines, ru = S.facts(HERE.parents[2] / REL), S.facts(RU / "umka_jazz_v6.ru.txt")
bad = [] if len(lines) == len(ru) else [f"{len(lines)} lines, the Russian song has {len(ru)}"]
for a, b in zip(lines, ru):
    if a.section != b.section:
        bad.append(f"line {a.index + 1}: section {a.section}, Russian {b.section}")
    if a.pattern != b.pattern:
        bad.append(f"line {a.index + 1}: stress pattern {a.pattern} ({len(a.pattern)}), Russian {b.pattern} ({len(b.pattern)}): {' '.join(a.tokens)}")
print(f"pattern_vs_russian: {len(bad)} violations")
for x in bad:
    print("  -", x)
if any(len(a.pattern) != len(b.pattern) for a, b in zip(lines, ru)) or len(lines) != len(ru):
    print("the words do not fit the tune (syllable count): nothing built")
    sys.exit(2)
a = json.loads((RU / f"jazz_ru_v6{tail}.stages.json").read_text(encoding="utf-8"))
(HERE / f"{NAME}.stages.json").write_text(json.dumps(a, ensure_ascii=False, indent=1), encoding="utf-8")
n = len(bad)
for stage in ("plan", "harmony", "skeleton", "rhythm", "surface"):
    v = getattr(S, "validate_" + stage)(lines, a)
    n += len(v)
    print(f"validate_{stage}: {len(v)} violations")
    for x in v:
        print("  -", x)
text = S.assemble(lines, a, REL, NAME).splitlines()
text[0] = f"# {NAME}: English words on the music of jazz_ru_v6{tail}, built by build_song_en.py from its stage tables"
(HERE / f"{NAME}.lead").write_text("\n".join(text) + "\n", encoding="utf-8")
sys.exit(1 if n else 0)

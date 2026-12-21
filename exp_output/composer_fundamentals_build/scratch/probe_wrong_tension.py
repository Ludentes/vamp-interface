"""Re-review probe (doubt a): a melody singing the natural 9 over a written 7b9 (a contradiction the old
written_tensions_sounded gate caught) -- gated or only reported as blocked at head? Also: does score_spec flag it?"""
import sys, tempfile
from pathlib import Path
REPO = Path("/home/newub/w/vamp-interface")
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "tests/music_symbolic"))
import test_patterns as tp
from scripts.music_symbolic.score import build_song
from scripts.music_symbolic import patterns as P
fx = dict(key="C", style="jazz_standard", bpm=120,
          chords="Dm7 | G7b9 | G7b9 | Cmaj7 | Dm7 | G7b9 | G7b9 | C6",
          pitches=[("A4", "A4", "A4", "A4"), ("A4", "A4", "A4", "G4")])
with tempfile.TemporaryDirectory() as d:
    spec = tp.lead(Path(d), "two_five", **fx)
    song = build_song(spec, transpose=0)
    notes = P.play(song, "jazz_swing", "comp", P.comp)
    r = P.check_rules(song, notes, [], "jazz_swing")
    print({k: r[k] for k in ("written_tensions", "written_tensions_sounded", "written_tensions_blocked",
                             "guide_tones_missing", "guide_tones_blocked")}, "broken:", P.rules_broken(r))
    try:
        from scripts.music_spec import score_spec
        import inspect
        fns = [n for n in dir(score_spec) if n.startswith(("check", "gate", "score"))]
        print("score_spec fns:", fns[:12])
    except Exception as e:
        print("score_spec import", e)

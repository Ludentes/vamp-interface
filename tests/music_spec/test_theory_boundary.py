"""music21 is imported only at the seams (composer-fundamentals design, *Boundaries*): the new harmony and meter
modules, and the existing edge uses (MusicXML export, the phrase corpus, the music_eval harness)."""
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

ALLOWED = {"scripts/music_spec/harmony.py", "scripts/music_spec/meter.py", "scripts/music_spec/to_musicxml.py",
           "scripts/music_spec/phrase_corpus.py", "scripts/music_eval/evaluate.py"}


def git_ls_files(root: str) -> list[str]:
    return subprocess.run(["git", "ls-files", root], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()


def read(p: str) -> str:
    return (REPO / p).read_text(encoding="utf-8")


def test_music21_imported_only_at_the_seams():
    hits = {p for p in git_ls_files("scripts") if p.endswith(".py") and re.search(r"^\s*(from|import) music21", read(p), re.M)}
    assert hits <= ALLOWED, sorted(hits - ALLOWED)

"""run_cover_remote.py with words respelled for ACE only. Our earlier English covers read 'Umka' as UM-ka although the guide
sings OOM-ka (results/umka_vowel_*.txt). The lyric file, the guide singer and the scorer keep the real spelling: only the text
sent to ACE changes, as scripts/music_spec/pronounce_ru.py does for Russian. Needs ACE_RESPELL, e.g. "Umka=Oomka"; same
arguments as run_cover_remote.py. --show prints the text ACE would get and stops (no server is contacted)."""
import os, re, sys
from pathlib import Path
F = Path(__file__).resolve().parents[4] / "exp_output/fundamentals_acceptance/scripts"; sys.path.insert(0, str(F))
show = "--show" in sys.argv and not sys.argv.remove("--show")
import run_cover_remote as RR  # noqa: E402
pairs = [p.split("=") for p in os.environ.get("ACE_RESPELL", "").split(",") if p]; plain = RR.RC.lyric_text
def lyric_text(path, mode):
    t = plain(path, mode)
    for a, b in pairs:
        t, k = re.subn(rf"\b{a}\b", b, t)
        if not k: sys.exit(f"ACE_RESPELL: no '{a}' in {path}")
    return t
RR.RC.lyric_text = lyric_text
if show: print(lyric_text(sys.argv[sys.argv.index("--lyrics") + 1], sys.argv[sys.argv.index("--lyric-mode") + 1])); sys.exit()
RR.RC.main()

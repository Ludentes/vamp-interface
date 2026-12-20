"""Probes for yue2_render.main: exit status on refusals/failures, outside-REPO drafts, name collisions.
No ComfyUI needed: the server address is unreachable on purpose. OUT and APPROVALS are redirected to a temp dir."""
import sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec import yue2_render as yr, listening_pack as lp

tmp = Path(tempfile.mkdtemp(dir=REPO / "exp_output/song_spec/review/repro-studio"))
yr.OUT = tmp / "render"; lp.APPROVALS = tmp / "approvals.json"
a = str(REPO / "data/song_spec/drafts/claude/en_A.abc"); b = str(REPO / "data/song_spec/drafts/kimi/en_A.abc")

print("--- unapproved, no flag: exit code =", yr.main([a, b, "--tag", "t"]), "files:", sorted(p.name for p in yr.OUT.glob("*")))
print("--- unreachable server: exit code =", yr.main([a, "--tag", "t", "--unapproved", "--server", "127.0.0.1:9"]))
print("--- two sources, same stem, one tag -> output names:")
print("   ", {Path(d).parent.name: f"t_{Path(d).stem}" for d in (a, b)})
outside = Path(tempfile.mkdtemp()) / "en_A.abc"; outside.write_text(Path(a).read_text())
try:
    yr.main([str(outside), "--tag", "t", "--unapproved", "--server", "127.0.0.1:9"])
except Exception as e:
    print("--- draft outside REPO: main RAISES", repr(e))
odd = tmp / "song.abc"; odd.write_text(Path(a).read_text())
try:
    yr.main([str(odd), "--tag", "t", "--unapproved", "--server", "127.0.0.1:9"])
except Exception as e:
    print("--- draft stem without a lang prefix: main RAISES", repr(e))

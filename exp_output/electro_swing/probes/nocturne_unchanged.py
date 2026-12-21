"""Probe (step 7): the nocturne accompaniment of every committed 4/4 draft is note for note the same at a given git
revision and in the working tree (the electro texture must not change the default).

Usage: python exp_output/electro_swing/probes/nocturne_unchanged.py REV
"""
import importlib
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def accomps(root: Path, drafts) -> dict:
    sys.path.insert(0, str(root))
    for m in [k for k in sys.modules if k.startswith("scripts")]:
        del sys.modules[m]
    spec = importlib.import_module("scripts.music_spec.spec")
    score = importlib.import_module("scripts.music_symbolic.score")
    accomp = importlib.import_module("scripts.music_symbolic.accomp")
    out = {}
    for d in drafts:
        try:
            sg = score.build_song(spec.load_draft(d))
            out[d.name] = [(n.onset, n.pitch, n.dur, n.vel, n.hand, n.role) for n in accomp.accompaniment(sg)]
        except ValueError as e:
            out[d.name] = f"error: {e}"
    sys.path.remove(str(root))
    return out


def main():
    drafts = sorted(p for p in (REPO / "data/song_spec/drafts").rglob("*.abc")
                    if subprocess.run(["git", "ls-files", "--error-unmatch", str(p)], cwd=REPO,
                                      capture_output=True).returncode == 0)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(f"git archive {sys.argv[1]} scripts | tar -x -C {td}", shell=True, check=True, cwd=REPO)
        (Path(td) / "data").symlink_to(REPO / "data")   # the old spec.py resolves lyric paths against its own root
        old = accomps(Path(td), drafts)
    new = accomps(REPO, drafts)
    built = sum(not isinstance(v, str) for v in new.values())
    diff = [k for k in old if old[k] != new[k]]
    print(f"{built} drafts built, {len(new) - built} refused (not 4/4 or unaligned); "
          + ("identical" if not diff else f"differ: {diff}"))
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())

"""Review probe: the old render_guides.py (3734e78, kept beside this file) and the new wrapper give byte-identical
guide audio and identical metadata (paths aside) for --acc steady, build and none on a real build.
Uses a build from the main checkout (git-ignored stems); skips when absent."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf
import numpy as np

WT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
BUILD = Path("/home/newub/w/vamp-interface/exp_output/music_symbolic/en_s5_awata")


@pytest.mark.skipif(not (BUILD / "final/stems").exists(), reason="no local build stems")
@pytest.mark.parametrize("acc", ["steady", "build", "none"])
def test_old_and_new_guides_identical(tmp_path, acc):
    # the old script computes REPO from parents[3]; run a copy placed at the old path depth inside tmp
    old_dir = tmp_path / "a" / "b" / "c"
    old_dir.mkdir(parents=True)
    old = old_dir / "render_guides.py"
    old.write_text((HERE / "old_render_guides_3734e78.py").read_text())
    (tmp_path / "scripts").symlink_to(WT / "scripts")  # old REPO = tmp_path; its imports resolve to the worktree
    outs = {}
    for tag, cmd in (("old", [sys.executable, "-I", str(old)]),
                     ("new", [sys.executable, "-I", str(WT / "exp_output/final_v3/scripts/render_guides.py")])):
        out = tmp_path / tag
        subprocess.run(cmd + [str(BUILD), "g", str(out), "--acc", acc], check=True, capture_output=True)
        outs[tag] = out
    name = "g" if acc == "steady" else f"g_acc-{acc}"
    a, _ = sf.read(outs["old"] / f"{name}_guide.flac")
    b, _ = sf.read(outs["new"] / f"{name}_guide.flac")
    assert np.array_equal(a, b)
    ma = json.loads((outs["old"] / f"{name}.json").read_text())
    mb = json.loads((outs["new"] / f"{name}.json").read_text())
    for m in (ma, mb):
        m.pop("audio"); m.pop("score_midi")
    assert ma == mb
    assert (outs["old"] / f"{name}_score.mid").read_bytes() == (outs["new"] / f"{name}_score.mid").read_bytes()

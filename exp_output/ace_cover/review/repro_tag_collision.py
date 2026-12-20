"""Repro: run_cover.make_tag ignores --timbre-crop (and the timbre reference's directory), so a second sweep arm
differing only in crop gets the same tag and is skipped as 'already done' (run_cover.py:183-185).
Run: uv run --no-project python exp_output/ace_cover/review/repro_tag_collision.py
"""
import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("run_cover", REPO / "exp_output/ace_cover/scripts/run_cover.py")
rc = importlib.util.module_from_spec(spec); sys.modules["run_cover"] = rc; spec.loader.exec_module(rc)

base = dict(song="en", guide="a_synth", mode="node", strength=1.0, noise=0.0, timbre_mode="reference",
            caption="style")
a = Namespace(**base, timbre_ref="/x/refs/voice_00001.flac", timbre_crop="3x10s")
b = Namespace(**base, timbre_ref="/x/refs/voice_00001.flac", timbre_crop="first_30s")
c = Namespace(**base, timbre_ref="/y/other/voice_00001.flac", timbre_crop="3x10s")
ta, tb, tc = rc.make_tag(a, 1), rc.make_tag(b, 1), rc.make_tag(c, 1)
print(ta, tb, tc, sep="\n")
assert ta == tb, "crop not in tag"
assert ta == tc, "ref directory not in tag"
print("REPRODUCED: crop and reference directory do not change the tag")

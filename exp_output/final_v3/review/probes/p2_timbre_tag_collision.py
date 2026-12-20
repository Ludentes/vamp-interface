"""Probe: run_ace.make_tag truncates the timbre reference to the first 24 chars of its stem, so two different
plain takes (whose stems start with the long plain tag) used as timbre refs give the same cover tag; the second
run is then skipped as 'exists'."""
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "exp_output/final_v3/scripts"))
import run_ace  # noqa: E402

d = Path(tempfile.mkdtemp())
g = d / "g.json"
g.write_text(json.dumps({"name": "v3_en_c1", "bpm": 66, "seconds": 150, "keyscale": "C major", "audio": "x.flac",
                         "score_midi": "s.mid"}))
tags = []
for ref in ("audio/plain/v3_en_plain_capA_dry_d189_s101_00001.flac",
            "audio/plain/v3_en_plain_capA_dry_d189_s107_00001.flac",
            "audio/plain/v3_en_plain_capA_dry_low_d189_s103_00001.flac"):
    a = Namespace(mode="cover", song="v3_en", caption="dry", lyric_mode="plain", guide=str(g), strength=0.7,
                  timbre_ref=ref, suffix="", no_aas=False)
    tags.append(run_ace.make_tag(a, 1))
    print(ref, "->", tags[-1])
print("distinct refs:", 3, "distinct tags:", len(set(tags)))

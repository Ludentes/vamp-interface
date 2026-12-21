"""Review probe (coverage, passes if the behaviour is right): stage_tempo on an electro_swing build overrides
--tempo phrase to flat, strips every pedal event, and logs the flag it overrode. Not covered by the branch's tests."""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

DRAFT = REPO / "data/song_spec/drafts/staged/en_S2.abc"


def test_tempo_stage_is_flat_without_pedal(tmp_path):
    import miditoolkit as mt
    from scripts.music_symbolic import build
    for ext in (".abc", ".lyrics.json"):
        shutil.copy(DRAFT.with_suffix(ext), tmp_path / f"es{ext}")
    side = json.loads((tmp_path / "es.lyrics.json").read_text())
    side["style"] = "electro_swing"
    (tmp_path / "es.lyrics.json").write_text(json.dumps(side))
    a = SimpleNamespace(no_breaths=False, transpose=None, tessitura=None, accomp_rule="auto", from_stage="score",
                        tempo="phrase", seed=0)
    ctx = build.Ctx(tmp_path / "es.abc", tmp_path / "out", a)
    build.stage_score(ctx)
    build.stage_perform(ctx)
    build.stage_tempo(ctx)
    d = ctx.read_log("tempo")
    assert d["choice"] == "flat" and d["tempo_flag"] == "phrase" and d["pedal"] == "none (electro_swing)"
    m = mt.MidiFile(str(ctx.out / "midi" / "piano.mid"))
    assert len(m.tempo_changes) == 1
    assert not [c for i in m.instruments for c in i.control_changes if c.number == 64]

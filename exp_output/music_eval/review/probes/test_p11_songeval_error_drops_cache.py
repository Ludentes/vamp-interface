"""PROBE (FAILS = bug, low): aesthetics.songeval/audiobox return {"error": ...} for EVERY path when the subprocess
fails, including paths whose scores are already cached, so one bad new file blanks the whole batch's aesthetics."""
import json
from scripts.music_eval import aesthetics as AE


class _R:
    stderr = "boom"; stdout = ""; returncode = 1


def test_cached_scores_survive_a_failing_new_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_EVAL_CACHE", str(tmp_path / "cache"))
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"aaa"); b.write_bytes(b"bbb")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "songeval.json").write_text(json.dumps({AE.sha256(a): {"Coherence": 3.0, "mean": 3.0}}))
    monkeypatch.setattr(AE, "_as_wavs", lambda paths, td: {AE.sha256(p): str(p) for p in paths})
    monkeypatch.setattr(AE.subprocess, "run", lambda *x, **k: _R())
    out = AE.songeval([str(a), str(b)])
    assert out[str(a)] == {"Coherence": 3.0, "mean": 3.0}, out

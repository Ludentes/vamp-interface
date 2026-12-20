"""PROBE (FAILS = env bug, medium-low): aesthetics runs SongEval/Audiobox via `uv run --no-project --with ...`
from inside the harness's own `uv run` env. The child inherits VIRTUAL_ENV, and uv layers the --with env on top of
it, so the 'own environment' sees the harness packages (scipy, mido, librosa, torch...) too. Run it only inside
uvrun.sh (it needs VIRTUAL_ENV set). Fix: pass env without VIRTUAL_ENV (or uv run --isolated)."""
import os, subprocess
import pytest


@pytest.mark.skipif(not os.environ.get("VIRTUAL_ENV"), reason="needs the uvrun.sh env")
def test_child_env_does_not_see_harness_packages():
    r = subprocess.run(["uv", "run", "--no-project", "--python", "3.12", "--with", "six", "python", "-I", "-c",
                        "import mido"], capture_output=True, text=True)
    assert r.returncode != 0, "mido (harness-only package) importable in the 'isolated' aesthetics env"

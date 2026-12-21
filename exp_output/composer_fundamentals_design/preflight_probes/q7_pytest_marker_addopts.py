"""Pre-flight probe q7 (F18): with `[tool.pytest.ini_options] addopts = "-m 'not render_smoke'"` in a
pyproject.toml, does a command-line `-m render_smoke` override it (later -m wins), and does the default run
deselect the marked test? Builds a throwaway project in a temp dir and runs .venv-music's pytest on it.
Run: .venv-music/bin/python -I <this file>"""
import json, pathlib, subprocess, sys, tempfile
out = {}
with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d)
    (p / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["src"]\naddopts = "-m \'not render_smoke\'"\n'
                                      'markers = [\n  "slow: slow",\n  "render_smoke: renders audio",\n]\n')
    (p / "test_x.py").write_text("import pytest\ndef test_plain(): pass\n@pytest.mark.render_smoke\ndef test_smoke(): pass\n")
    for label, extra in (("default", []), ("with -m render_smoke", ["-m", "render_smoke"])):
        r = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", *extra], cwd=p,
                           capture_output=True, text=True)
        out[label] = [l for l in r.stdout.splitlines() if "PASSED" in l] + r.stdout.strip().splitlines()[-1:]
print(out)
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))

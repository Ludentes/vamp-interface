"""Probe: staged_run.parse_json on common answer shapes; and what main()/run() do when Kimi fails:
quota (kimi-delegate exit 75) becomes process exit 1 (SystemExit with a message), and a non-zero exit /
timeout raises out of run() before log.json is written."""
import json
import subprocess
import tempfile
from pathlib import Path
from _common import staged, GOOD, PERIOD
from scripts.music_spec import staged_run

obj = '{"lines": [{"rhythm": "2 2 | 4"}]}'
cases = {
    "fenced json": f"```json\n{obj}\n```",
    "fenced JSON (upper)": f"```JSON\n{obj}\n```",
    "one-line fence": f"```json {obj} ```",
    "fence + trailing note": f"```json\n{obj}\n```\nNote: bars are `|`.",
    "two blocks, example last": f"```json\n{obj}\n```\nFor reference the format was:\n```\n{{\"lines\": [...]}}\n```",
    "bare json with prose": f"Here it is: {obj}",
}
for k, ans in cases.items():
    try:
        staged_run.parse_json(ans)
        print(f"{k}: parsed")
    except Exception as e:
        print(f"{k}: FAILS ({type(e).__name__})")

tmp = Path(tempfile.mkdtemp(prefix="staged_run_exit_"))
(tmp / "data/song_spec/lyrics").mkdir(parents=True)
(tmp / "data/song_spec/lyrics/umka.en.txt").write_text(PERIOD, encoding="utf-8")
staged_run.OUT, staged_run.DRAFTS, staged_run.REPO = tmp / "out", tmp / "drafts", tmp


class FakeProc:
    def __init__(self, rc):
        self.returncode, self.stdout, self.stderr = rc, "", "quota"


for rc in (75, 1):
    orig = subprocess.run
    subprocess.run = lambda *a, **k: FakeProc(rc)
    try:
        code = staged_run.main(["--lang", "en", "--name", f"exit{rc}"])
        print(f"kimi rc={rc}: main returned {code}")
    except SystemExit as e:
        print(f"kimi rc={rc}: SystemExit code={e.code!r} -> process exit status "
              f"{e.code if isinstance(e.code, int) else 1}")
    except Exception as e:
        print(f"kimi rc={rc}: {type(e).__name__} escapes main(); log.json written? "
              f"{(tmp / 'out' / f'exit{rc}' / 'log.json').exists()}")
    finally:
        subprocess.run = orig

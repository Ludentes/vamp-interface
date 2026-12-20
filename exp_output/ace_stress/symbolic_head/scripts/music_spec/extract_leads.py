"""Save lead sheets from a model's answer: blocks headed '=== NAME.lead ===' followed by a fenced block.

Usage: python -m scripts.music_spec.extract_leads ANSWER.md OUT_DIR  -> OUT_DIR/NAME.lead for each block
"""
import re
import sys
from pathlib import Path


def main(argv=None) -> int:
    answer, out = (argv or sys.argv[1:])[:2]
    text = Path(answer).read_text(encoding="utf-8")
    Path(out).mkdir(parents=True, exist_ok=True)
    found = re.findall(r"===\s*([\w.-]+\.lead)\s*===\s*```[^\n]*\n(.*?)```", text, re.S)
    for name, body in found:
        (Path(out) / name).write_text(body, encoding="utf-8")
        print(Path(out) / name)
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())

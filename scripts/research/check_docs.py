"""Check dated research documents against this project's own rules (CLAUDE.md, "Conventions").

    python3 scripts/research/check_docs.py            # documents from 2026-12-01 on
    python3 scripts/research/check_docs.py --since 2026-01-01

Exit code 1 when something is wrong. Older documents are left alone on purpose: they are fixed when touched.
"""
import argparse
import re
import sys
from pathlib import Path

STATUSES = {"live", "superseded", "archived"}
SOURCES_LOGGED_FROM = "2026-12-21"
DATED = re.compile(r"\d{4}-\d{2}-\d{2}-")


def check(root, since):
    topics = {p.stem: p.read_text(errors="replace") for p in (root / "_topics").glob("*.md")}
    listed = "\n".join(topics.values())
    found = []
    for path in sorted(root.glob("*.md")):
        if not DATED.match(path.name) or path.name[:10] < since:
            continue
        text = path.read_text(errors="replace")
        head = re.match(r"---\n(.*?)\n---", text, re.S)
        if not head:
            found.append((path.name, "no frontmatter"))
        else:
            fields = {k: v.strip() for k, v in re.findall(r"^(\w+):[ \t]*([^\n#]*)", head[1], re.M)}
            status, topic = fields.get("status", ""), fields.get("topic", "")
            if status not in STATUSES:
                found.append((path.name, f"status is '{status}'"))
            if topic not in topics:
                found.append((path.name, f"topic '{topic}' has no index"))
            if status == "superseded" and not fields.get("superseded_by"):
                found.append((path.name, "superseded without superseded_by"))
        if not re.search(re.escape(path.stem) + r"(?![\w-])", listed):
            found.append((path.name, "not listed in any topic index"))
        prose = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
        for heading in re.findall(r"^#+ \d+(?:\.\d+)*[.)] .*", prose, re.M):
            found.append((path.name, f"numbered heading: {heading}"))
    # Source folders before SOURCES_LOGGED_FROM predate save_source.py and keep their own report.md or pins.txt.
    for folder in sorted((root / "sources").glob("*/")):
        if DATED.match(folder.name) and folder.name[:10] >= max(since, SOURCES_LOGGED_FROM) and not (folder / "fetch-log.jsonl").exists():
            found.append((f"sources/{folder.name}", "source folder without fetch-log.jsonl"))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[2] / "docs/research")
    parser.add_argument("--since", default="2026-12-01")
    args = parser.parse_args()
    found = check(args.root, args.since)
    for name, problem in found:
        print(f"{name}: {problem}")
    print(f"{len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

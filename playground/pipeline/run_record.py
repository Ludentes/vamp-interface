"""The run record of one song: what each pipeline step chose, why, and which files it left (`run.json`).

A step file `<nn>-<id>.md` has a `# Title` and optional sections `## Chosen`, `## Why`, `## Alternatives` (bullets
`- what — effect`). A section or title may be given per language with ` (ru)` or ` (en)`; a text without the suffix
serves both. A file with none of these sections is all "chosen".
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LANGS = ("en", "ru")
KINDS = {".m4a": "audio", ".mp3": "audio", ".flac": "audio", ".wav": "audio", ".mid": "midi", ".json": "data",
         ".musicxml": "score", ".abc": "draft", ".lead": "draft", ".md": "text", ".txt": "text"}


def _both(texts: dict[str, str]) -> dict[str, str]:
    """`texts` by language ("" = no suffix) -> one text per language."""
    fallback = texts.get("") or next(iter(texts.values()), "")
    return {lang: texts.get(lang, fallback) for lang in LANGS}


def _parse_step(text: str) -> dict:
    sections: dict[str, dict[str, list[str]]] = {"title": {}, "chosen": {}, "why": {}, "alternatives": {}}
    body, current = [], None
    for line in text.splitlines():
        head = re.fullmatch(r"(#{1,2})\s+(.*?)(?:\s+\((en|ru)\))?\s*", line)
        if head and head.group(1) == "#":
            sections["title"][head.group(3) or ""] = [head.group(2)]
            current = None
        elif head and head.group(2).lower() in sections:
            current = sections[head.group(2).lower()].setdefault(head.group(3) or "", [])
        elif current is not None:
            current.append(line)
        else:
            body.append(line)
    joined = {name: {lang: "\n".join(lines).strip() for lang, lines in by.items()} for name, by in sections.items()}
    if not any(joined[k] for k in ("chosen", "why", "alternatives")):
        joined["chosen"] = {"": "\n".join(body).strip()}

    bullets = {lang: [re.split(r"\s+(?:—|--)\s+", b[2:].strip(), maxsplit=1) for b in block.splitlines()
                      if b.startswith(("- ", "* "))] for lang, block in joined["alternatives"].items()}
    alternatives = []
    for i in range(max(map(len, bullets.values()), default=0)):
        rows = {lang: rows[i] for lang, rows in bullets.items() if i < len(rows)}
        alternatives.append({"what": _both({k: r[0] for k, r in rows.items()}),
                             "effect": _both({k: r[1] if len(r) > 1 else "" for k, r in rows.items()})})
    return {"title": _both(joined["title"]), "chosen": _both(joined["chosen"]), "why": _both(joined["why"]),
            "alternatives": alternatives}


def _artefact(path: Path) -> dict:
    path = Path(path)
    full = path.resolve()
    shown = str(full.relative_to(REPO)) if full.is_relative_to(REPO) else str(full)
    entry = {"path": shown, "kind": KINDS.get(path.suffix.lower(), "file")}
    if not path.is_file():
        return entry | {"sha256": None, "missing": True}
    with open(path, "rb") as fh:
        return entry | {"sha256": hashlib.file_digest(fh, "sha256").hexdigest()}


def write_run(song_dir: Path, meta: dict, steps_dir: Path, artefacts: dict[str, list[Path]]) -> Path:
    """Write `song_dir/run.json`. `meta`: the song (title, language, style, key, bpm, metre) and optionally
    `commit`, recorded on each step. `artefacts`: step id -> files; a step with files but no step file is kept."""
    song = dict(meta)
    commit = song.pop("commit", None)
    steps, seen = [], set()
    for md in sorted(Path(steps_dir).glob("*.md")):
        step_id = re.sub(r"^\d+[-_]", "", md.stem)
        seen.add(step_id)
        steps.append({"id": step_id, **_parse_step(md.read_text(encoding="utf-8"))})
    for step_id in artefacts:
        if step_id not in seen:
            steps.append({"id": step_id, **_parse_step(f"# {step_id}\n")})
    for step in steps:
        step["artefacts"] = [_artefact(p) for p in artefacts.get(step["id"], [])]
        step["commit"] = commit
    path = Path(song_dir) / "run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"song": song, "steps": steps}, ensure_ascii=False, indent=1), encoding="utf-8")
    return path

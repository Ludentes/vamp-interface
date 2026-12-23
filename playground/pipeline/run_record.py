"""The run record of one song: what each pipeline step chose, why, and which files it left (`run.json`).

A step file `<nn>-<id>.md` (or `<nn>_<id>.md`) has a `# Title` (a leading "Step:" is dropped) and sections, each
written `## Name` or as a paragraph starting `**Name.**`: Chosen, Why ..., Alternative(s) ..., What the/an
alternative changes ... (kept as "sound"). Any other bold paragraph stays in "chosen" with its heading. A section or
title may be given per language with ` (ru)` or ` (en)`; a text without the suffix serves both. A file with none of
these sections is all "chosen". Alternatives are bullets, table rows, or one paragraph.
"""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LANGS = ("en", "ru")
KINDS = {".m4a": "audio", ".mp3": "audio", ".flac": "audio", ".wav": "audio", ".mid": "midi", ".json": "data",
         ".musicxml": "score", ".abc": "draft", ".lead": "draft", ".md": "text", ".txt": "text"}


def _both(texts: dict[str, str]) -> dict[str, str]:
    """`texts` by language ("" = no suffix) -> one text per language."""
    fallback = texts.get("") or next(iter(texts.values()), "")
    return {lang: texts.get(lang, fallback) for lang in LANGS}


SECTIONS = ("chosen", "why", "alternatives", "sound")


def _section(name: str) -> str | None:
    name = name.strip(" .:").lower()
    if name.startswith("chosen"):
        return "chosen"
    if name.startswith("why"):
        return "why"
    if name.startswith("alternative"):
        return "alternatives"
    if name == "sound" or (name.startswith("what") and "alternative" in name):
        return "sound"
    return None


def _split(text: str) -> list[str]:
    """"what — effect", "what: effect" or "what. effect" -> [what, effect]; a colon inside brackets is not one."""
    parts = re.split(r"\s+(?:—|--)\s+|:\s+(?![^()]*\))|\.\s+", text.strip(), maxsplit=1)
    return [parts[0].rstrip(".:"), parts[1] if len(parts) > 1 else ""]


def _entries(block: str) -> list[list[str]]:
    lines = block.splitlines()
    if not lines:
        return []
    if lines[0].startswith(("- ", "* ")):
        items: list[str] = []
        for line in lines:
            if line.startswith(("- ", "* ")):
                items.append(line[2:].strip())
            elif line.strip():
                items[-1] += " " + line.strip()
        return [_split(item) for item in items]
    if lines[0].startswith("|"):
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines if line.startswith("|")]
        return [[": ".join(r[:-1]), r[-1]] for r in rows[1:] if not all(set(c) <= set("-: ") for c in r)]
    return [_split(block)]


def _unwrap(text: str) -> str:
    """Markdown's reading of a single line break: the same paragraph. Blank lines, list items and table rows stay."""
    return re.sub(r"(?<!\n)\n(?!\n|[-*] |\|)", " ", text)


def parse_step(text: str) -> dict:
    """One step file -> {title, chosen, why, sound: {en, ru}, alternatives: [{what, effect}]}."""
    found: dict[str, dict[str, list[str]]] = {name: {} for name in ("title", *SECTIONS)}
    body, current, after_blank = [], None, True
    for line in text.splitlines():
        head = re.fullmatch(r"(#{1,2})\s+(.*?)(?:\s+\((en|ru)\))?\s*", line)
        bold = re.fullmatch(r"\*\*([^*]+?)\*\*\s*(.*)", line) if after_blank else None
        after_blank = not line.strip()
        if head and head.group(1) == "#":
            title = re.sub(r"^step:\s*", "", head.group(2), flags=re.I)
            found["title"][head.group(3) or ""] = [title[:1].upper() + title[1:]]
            current = None
        elif head and _section(head.group(2)):
            current = found[_section(head.group(2))].setdefault(head.group(3) or "", [])
        elif bold:
            label = re.fullmatch(r"(.*?)(?:\s*\((en|ru)\))?([.:]?)", bold.group(1).strip())
            name, lang = _section(label.group(1)), label.group(2) or ""
            current = found[name or "chosen"].setdefault(lang, [])
            current += ([""] if current else []) + [bold.group(2) if name else line]
        elif current is not None:
            current.append(line)
        else:
            body.append(line)
    joined = {name: {lang: "\n".join(lines).strip() for lang, lines in by.items()} for name, by in found.items()}
    if not any(joined[k] for k in SECTIONS):
        joined["chosen"] = {"": "\n".join(body).strip()}

    entries = {lang: _entries(block) for lang, block in joined["alternatives"].items()}
    alternatives = []
    for i in range(max(map(len, entries.values()), default=0)):
        rows = {lang: rows[i] for lang, rows in entries.items() if i < len(rows)}
        alternatives.append({"what": _both({k: r[0] for k, r in rows.items()}),
                             "effect": _both({k: r[1] for k, r in rows.items()})})
    return {**{k: _both({lang: _unwrap(v) for lang, v in joined[k].items()}) for k in ("title", "chosen", "why", "sound")}, "alternatives": alternatives}


def _artefact(path: Path) -> dict:
    path = Path(path)
    full = path.resolve()
    shown = str(full.relative_to(REPO)) if full.is_relative_to(REPO) else str(full)
    entry = {"path": shown, "kind": KINDS.get(path.suffix.lower(), "file")}
    if not path.is_file():
        return entry | {"sha256": None, "missing": True}
    with open(path, "rb") as fh:
        return entry | {"sha256": hashlib.file_digest(fh, "sha256").hexdigest()}


def write_run(song_dir: Path, meta: dict, steps_dir: Path | list[Path], artefacts: dict[str, list[Path]]) -> Path:
    """Write `song_dir/run.json`. `meta`: the song (title as {en, ru}, language, style, key, bpm, metre) and optionally
    `commit`, recorded on each step.
    `steps_dir`: one folder of step files or several, ordered together by number. `artefacts`: step id -> files; a step with files but no step file is kept."""
    song = dict(meta)
    commit = song.pop("commit", None)
    steps, seen, no_why, no_ru = [], set(), [], []

    def number(md: Path):
        m = re.match(r"\d+", md.stem)
        return (int(m.group()) if m else float("inf"), md.stem)

    folders = steps_dir if isinstance(steps_dir, list) else [steps_dir]
    for md in sorted((md for folder in folders for md in Path(folder).glob("*.md")), key=number):
        step_id = re.sub(r"^\d+[-_]", "", md.stem)
        text = md.read_text(encoding="utf-8")
        step = parse_step(text)
        if not step["why"]["en"]:
            no_why.append(md.name)
        if not re.search(r"^(#|\*\*).*\(ru\)", text, re.M):
            no_ru.append(md.name)
        seen.add(step_id)
        steps.append({"id": step_id, **step})
    if no_why:
        raise ValueError(f"steps with no \"why\": {', '.join(no_why)}. Every choice is explained; add a Why section")
    if no_ru:
        warnings.warn(f"steps with no Russian text: {', '.join(no_ru)}", stacklevel=2)
    for step_id in artefacts:
        if step_id not in seen:
            steps.append({"id": step_id, **parse_step(f"# {step_id}\n")})
    for step in steps:
        step["artefacts"] = [_artefact(p) for p in artefacts.get(step["id"], [])]
        step["commit"] = commit
    path = Path(song_dir) / "run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"song": song, "steps": steps}, ensure_ascii=False, indent=1), encoding="utf-8")
    return path

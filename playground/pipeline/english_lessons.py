"""The lessons' change to a song for each language, applied once the English song's audio is exported:

    .venv-music/bin/python -m playground.pipeline.english_lessons

It names both songs and puts the English words where the English texts quote Russian ones. Until then the committed
lessons play and quote the Russian song in both languages. Russian texts are not touched.
"""
from __future__ import annotations

import json

from playground.pipeline.make_song import SONGS

PAIR = {"en": "umka-jazz-en", "ru": "umka-jazz"}
LESSONS = SONGS.parent / "lessons"
QUOTES = {      # in order: the longer phrases first
    "dominant": [("the word “будит”", "the words “wakes them”"), ("“будит”", "“wakes them”"),
                 ("“спешки”", "“see ’em”")],
    "syncopation": [("the first “бросьте” starts", "“Rise” starts"), ("the first “бросьте” starts", "“Rise” starts"),
                    ("The second “бросьте” in A", "“Shine” in A")],
}


def switched(name: str, lesson: dict) -> dict:
    def change(node):
        if isinstance(node, dict):
            out = {k: change(v) for k, v in node.items()}
            if isinstance(out.get("en"), str):
                for old, new in QUOTES[name]:
                    out["en"] = out["en"].replace(old, new)
            return out
        return [change(v) for v in node] if isinstance(node, list) else node

    return change(lesson) | {"song": dict(PAIR)}


def main() -> None:
    if not (SONGS / PAIR["en"] / "song.json").is_file():
        raise SystemExit("english_lessons: export the English song first (make_song --song umka-jazz-en)")
    for name in QUOTES:
        path = LESSONS / f"{name}.json"
        lesson = switched(name, json.loads(path.read_text(encoding="utf-8")))
        path.write_text(json.dumps(lesson, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

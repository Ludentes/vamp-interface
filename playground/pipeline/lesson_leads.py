"""Write the lead sheets of the lessons' versions: `work/<song>/leads/<version>.lead`.

    .venv-music/bin/python -m playground.pipeline.lesson_leads
"""
from __future__ import annotations

from pathlib import Path

from playground.pipeline import lesson_variants as L
from playground.pipeline.make_song import WORKS, load_recipe

FROM_LEAD = {"major": L.with_major, "half-close": L.with_half_close, "surprise": L.with_surprise,
             "straight": lambda text: text, "no-motif": L.without_motif, "same-middle": L.with_same_middle}
FROM_SQUARE = {"wrong-stress": L.with_wrong_stress}
JAZZ, BLUES = ("umka-jazz", "umka-jazz-en"), ("umka-blues", "umka-blues-en")


def leads(song: str) -> dict[str, str]:
    """{version: lead text}."""
    if song in BLUES:
        text = (WORKS / song / "song.lead").read_text(encoding="utf-8")
        return {"original": text, "no-blue-notes": L.without_blue_notes(text)}
    recipe = load_recipe(song)
    lead, square = (p.read_text(encoding="utf-8") for p in (recipe.lead, recipe.square))
    return {k: f(lead) for k, f in FROM_LEAD.items()} | {k: f(square) for k, f in FROM_SQUARE.items()}


def path(song: str, version: str) -> Path:
    return WORKS / song / "leads" / f"{version.replace('-', '_')}.lead"


def main() -> None:
    for song in (*JAZZ, *BLUES):
        for version, text in leads(song).items():
            out = path(song, version)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(out.relative_to(WORKS))


if __name__ == "__main__":
    main()

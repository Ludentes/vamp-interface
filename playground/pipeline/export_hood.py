"""The numbers and sounds of "Under the hood" (`public/hood/`), read from the number guide's own files:

  .venv-music/bin/python -m playground.pipeline.export_hood          numbers and sounds (needs the trace and the takes)
  .venv-music/bin/python -m playground.pipeline.export_hood --sounds sounds only

The trace and the takes are not in git; the exported numbers are, so a fresh clone shows the pages without the sound."""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from playground.pipeline.make_choose import excerpt

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "exp_output/number_guide"
CHAPTER = ROOT / "docs/number-guide/generator.md"
SONG = ROOT / "playground/public/songs/umka-jazz/song.json"
OUT = ROOT / "playground/public/hood"

ARMS = {"A": "base", "B": "read7", "C": "strong7"}      # the page's letters, the lab's names
READING = [(2, 6), (3, 10), (3, 11), (4, 3), (5, 8), (5, 9), (6, 8)]
SONGS = {"jazz-ru": ("heads_off", "Russian jazz"), "blues-ru": ("heads_off_blues", "Russian blues"),
         "jazz-en": ("heads_off_en", "English jazz")}
SEED = 6
EXCERPT_S = (0.0, 16.2)          # the first two lines; the next word starts at 16.65 s
WORD = 3                         # «флешки», the fourth sung word
STEP_S = 0.08                    # one sound token
TOP = 5
LYRICS, HEADER = 269, 9          # tokens: lyrics (a heading of nine first), one for a voice sample, then the caption


class HoodError(ValueError):
    pass


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(share: float) -> int:
    return int(share * 100 + 0.5)


def songs() -> list[dict]:
    """Words heard and notes on the tune, medians of eight takes; refused if the guide's table says otherwise."""
    made = []
    for song_id, (folder, name) in SONGS.items():
        results = GUIDE / folder / "results"
        tune = read(results / "tune.json")
        dims = {k: [read(results / f"harness/{arm}_s{s}.json")["dims"] for s in range(1, 9)] for k, arm in ARMS.items()}
        words = {k: percent(statistics.median(d["intelligibility"]["word_recall"] for d in v)) for k, v in dims.items()}
        notes = {k: percent(tune[arm]["notes_right"]) for k, arm in ARMS.items() if arm in tune}
        if set(notes) != set(ARMS):
            raise HoodError(f"{folder}: tune.json lacks {set(ARMS) - set(notes)}; run tune_check.py for all arms")
        row = {"id": song_id, "takes": 8, "words": words, "tune": notes,
               "shuffled": percent(tune["read7"]["same_notes_shuffled"])}
        table = re.search(rf"^\| {name} \|(.*)\|$", CHAPTER.read_text(encoding="utf-8"), re.M)
        said = [int(x) for x in re.findall(r"(\d+) %", table[1])] if table else []
        want = [*(x[k] for x in (words, notes) for k in "ACB"), row["shuffled"]]            # the order of its columns
        if said != want:
            raise HoodError(f"{name}: the guide says {said}, the measurements {want}")
        made.append(row)
    return made


def of_eight(arm: str, dim: str, key: str) -> list[float]:
    """One number of the test bench for each of the eight takes of the Russian jazz."""
    return [read(GUIDE / f"heads_off/results/harness/{arm}_s{s}.json")["dims"][dim][key] for s in range(1, 9)]


def clicks() -> dict[str, float]:
    return {k: statistics.median(of_eight(arm, "artifacts", "clicks")) for k, arm in ARMS.items()}


def rhythm() -> dict[str, int]:
    """Note starts within 100 ms of the written ones (F1)."""
    return {k: percent(statistics.median(of_eight(arm, "melody", "onset_f1_100ms"))) for k, arm in ARMS.items()}


def switched_off() -> dict[str, list[list[int]]]:
    return {"B": [list(h) for h in READING],
            "C": sorted(read(GUIDE / "heads_off/results/arms.json")["strong7"]["heads"])}


def strength() -> dict:
    """How much each group adds to the state: size of what is missing when it is off (first step)."""
    text = (GUIDE / "reviews/adversarial-probes/p1.out").read_text(encoding="utf-8")
    size = {name: float(re.search(rf"^{re.escape(name)}.*?\((\d+\.\d+), ", text, re.M)[1])
            for name in ("read7", "randA", "randB", "seven largest non-reading")}
    weak = [size["randA"], size["randB"]]
    return {"B": round(size["read7"], 1), "C": round(size["seven largest non-reading"], 1),
            "random": [round(w, 1) for w in weak], "times_less": [round(size["read7"] / w) for w in weak]}


def moments(word: dict) -> range:
    """The sound tokens of a sung word, cut as attention_heads.py cuts them for the map."""
    first = int(word["start"] / STEP_S)
    return range(first, max(first + 1, int(word["end"] / STEP_S)))


def kind(i: int, text: str, inside: bool) -> str:
    if i == LYRICS:
        return "voice"
    if i > LYRICS:
        return "end" if text == "<|endoftext|>" else "caption"
    if i < HEADER:
        return "header"
    if text == "\u0301":
        return "stress"
    return "piece" if inside else "mark"


def heads(trace: dict, saved: dict) -> dict:
    """The map (share on the word being sung, averaged over all words) and what each head looks at over our word."""
    names = trace["str_lyrics"] + ["<voice>"] + trace["str_qwen3_06b"]
    if len(trace["str_lyrics"]) != LYRICS:
        raise HoodError(f"{len(trace['str_lyrics'])} lyric tokens, not {LYRICS}")
    words, layers = saved["words"], len(trace["xattn_full"])
    ours = words[WORD]["tokens"]
    owner = {i: "".join(names[t] for t in w["tokens"]).replace("\u0301", "").strip() for w in words for i in w["tokens"]}
    at = list(moments(words[WORD]))
    sung = [f for i, w in enumerate(words) if owner[w["tokens"][0]] != owner[ours[0]] for f in moments(w)]
    share = [[0.0] * 16 for _ in range(layers)]
    for h in saved["heads"]:
        share[h["layer"]][h["head"]] = round(h["on"] * 100, 1)
    looks, used = [], set()
    for layer in range(layers):
        attention = trace["xattn_full"][layer].float()
        during, other = attention[:, at].mean(1), attention[:, sung].mean(1)
        for h in range(attention.shape[0]):
            top = during[h].topk(TOP)
            used |= set(top.indices.tolist())
            looks.append({"top": [[i, round(v * 100, 1)] for i, v in zip(top.indices.tolist(), top.values.tolist())],
                          "now": round(float(during[h, ours].sum()) * 100, 1),
                          "other": round(float(other[h, ours].sum()) * 100, 1)})
    tokens = {str(i): {"text": names[i].strip() or "↵", "kind": kind(i, names[i], i in owner),
                       **({"word": owner[i]} if i in owner else {}),
                       **({"again": True} if i not in ours and owner.get(i) == owner[ours[0]] else {})} for i in sorted(used)}
    stares = [h["stare_token"] for h in saved["heads"]]
    return {"layers": layers, "per_layer": 16, "total": len(saved["heads"]), "sung_words": len(words), "share": share,
            "looks": looks, "tokens": tokens, "off": switched_off(), "off_count": len(READING),
            "steps": len(trace["steps"]),
            "stare": {"token": ours[2], "heads": stares.count(ours[2]),
                      "reading": sum(h["stare_token"] == ours[2] and (h["layer"], h["head"]) in READING for h in saved["heads"])}}


def start(trace: dict, saved: dict) -> dict:
    """Numbers of the start page: what the word is at each stop on its way."""
    melody = next(v for v in read(SONG)["variants"] if v["id"] == "original")["melody"]
    first = next(i for i, n in enumerate(melody) if n["syllable"].startswith("фл"))
    word = saved["words"][WORD]
    levels = [8, 8, 8, 5, 5, 5]                    # digits of one code (docs/number-guide/codes.md)
    size = 1
    for n in levels:
        size *= n
    channels, samples = trace["audio"].shape
    seconds = samples / trace["sr"]
    code_s = seconds / trace["fsq_code"].shape[1]
    return {"take": "chiA_s6", "word_s": [round(word["start"], 2), round(word["end"], 2)], "seconds": round(seconds),
            "pitches": [melody[first]["pitch"], melody[first + 1]["pitch"]], "notes": len(melody),
            "codes": trace["fsq_code"].shape[1], "codes_per_s": round(1 / code_s), "vocabulary": size,
            "pieces": [trace["str_lyrics"][i].strip() for i in word["tokens"]],
            "piece_count": len(word["tokens"]), "steps": len(trace["steps"]),
            "state": [trace["steps"][0]["x"].shape[1], trace["steps"][0]["x"].shape[2]],
            "samples_per_s": trace["sr"], "channels": channels}


def numbers() -> dict[str, dict]:
    import torch                                     # only here: the sounds and the tests of the page do without

    saved = read(GUIDE / "chiA_s6/heads.json")
    trace = torch.load(GUIDE / "chiA_s6/trace.pt", weights_only=False)
    table = read(GUIDE / "heads_off/results/tune.json")
    return {"words": {"songs": songs(), "heads": heads(trace, saved), "strength": strength(), "clicks": clicks(), "rhythm": rhythm(),
                      "notes_with_a_pitch": percent(table["read7"]["notes_with_a_pitch"]),
                      "versions": [{"id": k, "file": f"words_{k}.m4a", "length_s": round(EXCERPT_S[1] - EXCERPT_S[0], 3)}
                                   for k in ARMS]},
            "start": start(trace, saved)}


def sounds() -> None:
    for letter, arm in ARMS.items():
        source = GUIDE / f"heads_off/audio/{arm}_s{SEED}.flac"
        if not source.is_file():
            raise SystemExit(f"export_hood: no {source} (the takes are not in git)")
        excerpt(source, *EXCERPT_S, OUT / f"words_{letter}.m4a")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sounds", action="store_true")
    only_sounds = parser.parse_args().sounds
    OUT.mkdir(parents=True, exist_ok=True)
    sounds()
    if not only_sounds:
        for page, data in numbers().items():
            (OUT / f"{page}.data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
                                                   encoding="utf-8")

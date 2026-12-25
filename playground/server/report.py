"""What listeners answered, as totals: python3 playground/server/report.py [answers.sqlite] [--key key.json]

One person is one vote a question, however many rounds they played. No random numbers and no days are shown."""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent


def chance(a: int, b: int) -> float:
    """How often votes split at least this unevenly if nobody hears a difference."""
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(a, b), n + 1)) / 2 ** n) if n else 1.0


def table(head: list[str], rows: list) -> list[str]:
    cell = lambda x: str(x).replace("|", "/").replace("\n", " ")
    line = lambda r: "| " + " | ".join(map(cell, r)) + " |"
    return [line(head), "|" + "---|" * len(head), *map(line, rows), ""]


def pairs(rows: list, key: dict) -> tuple[list[str], int]:
    """rows: (listener, question, answer, detail) in the order given"""
    votes, repeats, unknown = defaultdict(lambda: defaultdict(int)), defaultdict(list), 0
    # A side is known by its number; its name may have been changed since, and the newest one is shown.
    labels = defaultdict(dict)
    for entry in key.values():
        for question, side in entry.get("sides", {}).items():
            labels[question][side["side"]] = side["label"]
    before: dict = {}
    for listener, question, answer, detail in rows:
        names = {stem: key.get(stem, {}).get("sides", {}).get(question, {}).get("side") for stem in (detail.get("a"), detail.get("b"))}
        if None in names.values() or len(set(names.values())) != 2 or answer not in (*names, "same"):
            unknown += 1
            continue
        vote = {0: 1, 1: -1}.get(names.get(answer), 0)
        take = (listener, question, *sorted(names))
        if detail.get("repeat"):
            if take in before:
                repeats[question].append(before[take] == vote)
        else:
            before[take] = vote
            votes[question][listener] += vote
    out = []
    for question in sorted(votes):
        one, two = labels[question][0], labels[question][1]
        v = votes[question].values()
        a, b = sum(x > 0 for x in v), sum(x < 0 for x in v)
        same = repeats[question]
        out.append((question, one, a, two, b, len(v) - a - b, f"{chance(a, b):.2f}", f"{sum(same)} of {len(same)}" if same else "-"))
    return table(["Question", "One side", "People for it", "Other side", "People for it", "No preference", "Chance", "Same answer when asked again"], out), unknown


def genres(rows: list, key: dict) -> tuple[list[str], int]:
    heard, unknown = defaultdict(Counter), 0
    for _, _, answer, detail in rows:
        k = key.get(detail.get("take"), {})
        if "genre" in k:
            heard[k["genre"], k.get("guide", "")][answer] += 1
        else:
            unknown += 1
    out = [(genre, guide, f"{c[genre]} of {c.total()}", ", ".join(f"{a} {n}" for a, n in sorted(c.items(), key=lambda x: (-x[1], x[0]))))
           for (genre, guide), c in sorted(heard.items())]
    return table(["Genre we asked for", "Made with", "Recognised", "Heard as"], out), unknown


NEAR_S = 3        # marks this close to the one before are one place: people tap a little late, each in their own time


def places(rows: list, key: dict) -> list[str]:
    marks = defaultdict(list)
    for listener, what, fault, detail in rows:
        k = key.get(what.removeprefix("excerpt/"))
        name = f"{k.get('song') or k.get('genre')}, {', '.join(s['label'] for s in k['sides'].values()) or k.get('guide')} ({what.removeprefix('excerpt/')})" if k else what
        second = detail.get("second")
        marks[name, str(detail.get("version") or "-")].append((float(second) if isinstance(second, (int, float)) else 0.0, listener, fault))
    out = []
    for (name, version), found in marks.items():
        groups: list[list] = []
        for mark in sorted(found):
            if groups and mark[0] - groups[-1][-1][0] <= NEAR_S:
                groups[-1].append(mark)
            else:
                groups.append([mark])
        clock = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"
        for g in groups:
            first, last = clock(g[0][0]), clock(g[-1][0])
            said = Counter(fault for _, fault in {(who, fault) for _, who, fault in g})
            out.append((name, version, first if first == last else f"{first}-{last}", len({who for _, who, _ in g}), ", ".join(f"{f} {n}" for f, n in said.most_common())))
    return table(["Recording", "Version", "Place", "People", "What"], sorted(out, key=lambda r: (-r[3], r)))


def report(db: Path, key_file: Path = HERE.parent / "choose/key.json") -> str:
    if not Path(db).exists():
        raise SystemExit(f"no answers yet: {db}")
    key = json.loads(Path(key_file).read_text(encoding="utf-8")) if Path(key_file).exists() else {}
    c = sqlite3.connect(db)
    people, = c.execute("select count(distinct listener) from answers").fetchone()
    lessons = c.execute("""select question, lang, answer, count(*) as votes from answers
                           where kind = 'lesson' and n in (select max(n) from answers group by listener, kind, question)
                           group by question, lang, answer order by question, lang, votes desc, answer""").fetchall()
    get = lambda kind: [(who, q, a, json.loads(d)) for who, q, a, d in c.execute("select listener, question, answer, detail from answers where kind = ? order by n", (kind,))]
    pair_rows, genre_rows = get("pair"), get("genre")
    marks = get("fault")
    c.close()
    out, lost = [f"{people} {'person' if people == 1 else 'people'} answered.", ""], 0
    if pair_rows:
        part, n = pairs(pair_rows, key); lost += n
        out += ["Which sounds better", "", *part]
    if genre_rows:
        part, n = genres(genre_rows, key); lost += n
        out += ["Which genre do you hear (answers, not people)", "", *part]
    if marks:
        out += ["Something sounds wrong", "", *places(marks, key)]
    if lessons:
        out += ["Lessons", "", *table(["Lesson", "Page in", "Answer", "People"], lessons)]
    if lost:
        out.append(f"{lost} answers are about recordings that the key does not know ({key_file}).")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("answers", nargs="?", type=Path, default=HERE / "answers.sqlite")
    ap.add_argument("--key", type=Path, default=HERE.parent / "choose/key.json")
    a = ap.parse_args()
    print(report(a.answers, a.key))

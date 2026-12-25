"""What listeners answered, as totals: python3 playground/server/report.py [answers.sqlite]

Each person counts once a question, with the last answer. No random numbers and no days are shown."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def report(db: Path) -> str:
    if not Path(db).exists():
        raise SystemExit(f"no answers yet: {db}")
    c = sqlite3.connect(db)
    people, = c.execute("select count(distinct listener) from answers").fetchone()
    rows = c.execute("""select kind, question, answer, count(*) as votes from answers
                        where kind != 'fault' and n in (select max(n) from answers group by listener, kind, question)
                        group by kind, question, answer order by kind, question, votes desc, answer""").fetchall()
    c.close()
    cell = lambda x: str(x).replace("|", "/").replace("\n", " ")
    return "\n".join([f"{people} {'person' if people == 1 else 'people'} answered.", "", "| Kind | Question | Answer | People |", "|---|---|---|---|"] + ["| " + " | ".join(map(cell, r)) + " |" for r in rows])


if __name__ == "__main__":
    print(report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "answers.sqlite"))

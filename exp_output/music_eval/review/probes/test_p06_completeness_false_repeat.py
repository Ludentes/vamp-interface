"""PROBE (FAILS = bug): completeness counts a line SUNG ONCE as 'repeated' when its words are paired but none has a
paired neighbour (ASR inserts a token between words, e.g. melisma 'oh', or alternates right/wrong words on a short
line). Such pairings are not 'anchored', so they fall into the 'unpaired' run the repeat search scans, and that
search re-uses hypothesis words the main alignment already paired. Line status stays 'ok' AND it is 'repeated'.
(First version with alternating substitutions on a 9-word line passed: 5/9 < REPEAT_COV; kept as the second test.)"""
from scripts.music_eval import completeness as C

LINES = [s.split() for s in ("in the dark museum halls the kiosks softly glow",
                             "every heartbeat says im alive steady sure and slow",
                             "light the halls like a new year tree")]


def test_line_with_inserted_tokens_sung_once_is_not_repeated():
    ins = [t for w in LINES[1] for t in (w, "oh")]
    hyp = LINES[0][:-1] + ["qqqq"] + ins + LINES[2][1:]
    r = C.analyse(LINES, hyp)
    assert r["lines"][1]["status"] == "ok"
    assert r["repeated_lines"] == 0, r["repeats"]


def test_alternating_errors_long_line_not_repeated():   # passes today (5/9 < 0.6), kept as a guard
    noisy = [w if i % 2 == 0 else "zzzz" for i, w in enumerate(LINES[1])]
    hyp = LINES[0][:-1] + ["qqqq"] + noisy + ["qqqq"] + LINES[2][1:]
    assert C.analyse(LINES, hyp)["repeated_lines"] == 0


def test_short_line_alternating_error_not_repeated():
    lines = LINES[:1] + [["one", "button", "wakes", "the", "rooms"]] + LINES[2:]
    hyp = LINES[0][:-1] + ["qqqq", "one", "zzzz", "wakes", "yyyy", "rooms", "qqqq"] + LINES[2][1:]
    r = C.analyse(lines, hyp)
    assert r["repeated_lines"] == 0, r["repeats"]

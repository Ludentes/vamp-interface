"""CPU probe: where each pushed syllable lands in the built score (score -> tempo stages, flat tempo), before any audio.

For every push found in the draft (check_draft.py's push list), look up the same note in the build's vocal events
(logs/score.json, intro shifted), and report: its onset and felt beat in seconds on the build timeline (tempo.json's
flat map), whether the note is still held over the felt beat (no breath or other vocal event inserted before it),
the kick under the felt beat, and whether an accompaniment stab sounds at the push onset.

Usage: .venv-music/bin/python exp_output/electro_swing/acceptance/probes/push_landing.py NAME [NAME ...]
Writes exp_output/electro_swing/acceptance/probes/out/push_landing_<NAME>.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
A = REPO / "exp_output/electro_swing/acceptance"
sys.path.insert(0, str(A / "scripts"))
from check_draft import check  # noqa: E402

EPS = 1e-6


def probe(name: str) -> dict:
    c = check(name)
    b = A / "builds" / name / "logs"
    sc = json.loads((b / "score.json").read_text(encoding="utf-8"))
    tl = json.loads((b / "tempo.json").read_text(encoding="utf-8"))
    assert len(tl["tempo_map"]) == 1, f"probe assumes a flat tempo, got {tl['choice']}"
    bpm = tl["tempo_map"][0][1]
    intro = sc["form"]["intro_quarters"]
    shift = sc["form"]["transpose_semitones"]
    vocal = sorted(sc["vocal"], key=lambda e: e["onset_q"])
    kicks = {round(d["onset_q"], 6) for d in sc["drums"] if d["kind"] == "kick"}
    stabs = {round(n["onset_q"], 6) for n in sc["accompaniment"] if n.get("role") == "stab"}
    rows, problems = [], []
    for p in c["pushes"]["list"]:
        on, felt = p["onset_q"] + intro, p["felt_q"] + intro
        hits = [e for e in vocal if abs(e["onset_q"] - on) < EPS and e["kind"] in ("word", "cont")]
        if not hits:
            problems.append(f"{p['text']} (line {p['line']}): no vocal note at q{on}")
            continue
        e = hits[0]
        later = [x for x in vocal if x["onset_q"] > on + EPS]
        nxt = later[0] if later else None
        held = e["onset_q"] + e["dur_q"]
        reaches = nxt is None or nxt["onset_q"] > felt - EPS
        row = {"text": p["text"], "build_syllable": e["syllable"], "line": p["line"],
               "onset_s": round(on * 60 / bpm, 3), "felt_s": round(felt * 60 / bpm, 3),
               "early_ms": round((felt - on) * 60000 / bpm, 1), "note_end_s": round(held * 60 / bpm, 3),
               "note_held_over_beat": held > felt - EPS,
               "next_event": None if nxt is None else f"{nxt['kind']} '{nxt['syllable']}' at {nxt['onset_q'] * 60 / bpm:.3f}s",
               "nothing_before_felt_beat": reaches, "kick_on_felt_beat": round(felt, 6) in kicks,
               "stab_at_push_onset": round(on, 6) in stabs}
        if e["syllable"] != p["text"]:
            problems.append(f"{p['text']}: build note sings '{e['syllable']}'")
        if not reaches:
            problems.append(f"{p['text']} at {row['onset_s']}s: {row['next_event']} comes before the felt beat {row['felt_s']}s")
        rows.append(row)
    out = {"name": name, "bpm": bpm, "intro_quarters": intro, "transpose": shift, "pushes": rows,
           "pushes_in_draft": c["pushes"]["count"], "found": len(rows), "held_over_beat": sum(r["note_held_over_beat"] for r in rows),
           "kick_on_felt": sum(r["kick_on_felt_beat"] for r in rows), "stab_at_onset": sum(r["stab_at_push_onset"] for r in rows),
           "problems": problems}
    (A / "probes/out").mkdir(parents=True, exist_ok=True)
    (A / "probes/out" / f"push_landing_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    for n in sys.argv[1:]:
        o = probe(n)
        print(f"{n}: {o['found']}/{o['pushes_in_draft']} pushes found, held over beat {o['held_over_beat']}, kick on felt beat "
              f"{o['kick_on_felt']}, stab at onset {o['stab_at_onset']}, problems {o['problems'] or 'none'}")
        for r in o["pushes"]:
            print(f"  line {r['line']:2d} {r['text']:6s} {r['onset_s']:7.3f}s -> {r['felt_s']:7.3f}s ({r['early_ms']} ms early), "
                  f"held to {r['note_end_s']:.3f}s; next {r['next_event']}")

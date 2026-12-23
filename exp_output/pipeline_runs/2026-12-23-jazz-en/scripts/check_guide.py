"""Checks on one built English guide. Usage (repo root): .venv-music/bin/python .../check_guide.py NAME     (builds/NAME)
1. same music: the built score equals the Russian build's (test_same_music.py --builds);
2. words: the phonemes the engine sang (openutau/vocal_vib.phonemes.json) against CMUdict, one row per word:
   ok; ok* = sung as a dictionary reading, but others exist under the same stress; CHECK = right by our own reading (lexicon, by
   hand, chosen), not by CMUdict alone; WRONG = no reading with the sung syllables and marked stress matches.
   Vowels (or an l/r/w/y right before them) must start on their notes;
3. durations of the sung notes: no syllable over 1.0 s (line end 1.2 s), no lone short syllable (check_rules.py's rule);
4. dropouts.py on the full carved guide: none after the first sung note;
5. the guide's clearance gate. It also lists the notes of every word of 3+ syllables (is the stressed one longest and highest?).
Writes results/words_NAME.md and results/guide_check_NAME.txt; exit 1 on a failure."""
import json, re, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(REPO))
from exp_output.fundamentals_acceptance.jazz_en import english as EN  # noqa: E402
R = Path(__file__).resolve().parents[1]; n = sys.argv[1]; B = R / "builds" / n; F = REPO / "exp_output/fundamentals_acceptance"
out, bad = [], []
def say(x): out.append(x); print(x)
def res(name, ok, text): say(f"{'PASS' if ok else 'FAIL'}  {name}: {text}"); ok or bad.append(name)

ru = "jazz_ru_v6_square" if n.endswith("_square") else "jazz_ru_v6"; O = R.parent / "2026-12-23-jazz/builds"
# the band engine changed after the first Russian build (fixes 8bc54c24, 980c4b8b), so compare with the newest build of the song
ru = max((O / x for x in (ru, ru + "_hard") if (O / x / "logs/score.json").exists()), key=lambda b: (b / "logs/score.json").stat().st_mtime)
ver = re.fullmatch(r"jazz_en_(\w+?)(_square)?", n)[1]
p = subprocess.run([sys.executable, "-m", "exp_output.fundamentals_acceptance.jazz_en.test_same_music", ver, "--builds", str(B / "logs/score.json"), str(ru / "logs/score.json")], cwd=REPO, capture_output=True, text=True)
res("same music as the Russian build", p.returncode == 0, (p.stdout or p.stderr[-400:]).strip().replace(str(R.parent) + "/", ""))

S = json.loads((B / "logs/score.json").read_text()); P = json.loads((B / "openutau/vocal_vib.phonemes.json").read_text())["notes"]
V = S["vocal"]; spq = 60 / S["bpm"]
assert len(V) == len(P) and all((v["kind"] == "breath") == (q["Lyric"] == "AP") for v, q in zip(V, P)), "score and rendered notes differ"
T, tally, late, polys = ["| line | word | sung | dictionary reading | source | verdict |", "|---|---|---|---|---|---|"], {}, [], []
name = lambda p: "C C# D Eb E F F# G Ab A Bb B".split()[p % 12] + str(p // 12 - 1)
for w in S["words"]:
    ph = [x for i in w["notes"] for x in P[i]["phonemes"]]; sung = [x["Phoneme"].split("/")[-1].upper() for x in ph]
    src, rs = EN.readings(w["text"]); fit = [r for r in rs if EN.fits(r, len(w["notes"]), w["stress"])]
    m = [r for r in fit if EN.plain(r) == sung]; others = {tuple(EN.plain(r)) for r in fit}
    d = "WRONG" if not m or any(x["Error"] for x in ph) else "CHECK" if src != "CMUdict" else "ok" if len(others) == 1 else "ok*"
    # a note starts on its vowel, or on the l/r/w/y right before it (the English phonemizer's rule: fr|ee, m|useum)
    von = [(x["PositionMs"], ph[k - 1]["PositionMs"] if k and sung[k - 1] in ("L", "R", "W", "Y") else None) for k, (x, s) in enumerate(zip(ph, sung)) if s in EN.VOW]
    if len(von) != len(w["notes"]) or any(min(abs(t - P[i]["note_ms"]) for t in a if t is not None) > 5 for a, i in zip(von, w["notes"])): late.append(f"{w['text']} (line {w['line'] + 1})")
    tally[d] = tally.get(d, 0) + 1
    T.append(f"| {w['line'] + 1} | {w['marked']} | {' '.join(sung)} | {' / '.join(m) if d in ('ok', 'CHECK') else ' / '.join(fit or rs)} | {src} | {d} |")
    if len(w["notes"]) >= 3:
        vs = [V[i] for i in w["notes"]]; st = vs[w["stress"]]; top = all(st["pitch"] >= v["pitch"] for v in vs); lng = all(st["dur_q"] >= v["dur_q"] - 1e-6 for v in vs); tie = sum(abs(v["dur_q"] - st["dur_q"]) < 1e-6 for v in vs) > 1
        polys.append(f"      line {w['line'] + 1} {w['marked']}: " + ", ".join(f"{v['syllable']} {name(v['pitch'])} {v['dur_q'] * spq:.2f} s" for v in vs) + f"; stressed '{st['syllable']}' {'highest' if top else 'NOT highest'}, {'NOT longest' if not lng else 'only equally long' if tie else 'longest'}")
(R / f"results/words_{n}.md").write_text(f"# Words of {n}: sung phonemes against CMUdict\n\nVerdicts: see `scripts/check_guide.py`.\n\n" + "\n".join(T) + "\n", encoding="utf-8")
res("words", not tally.get("WRONG"), f"{len(S['words'])} words, {tally}")
for t in T[2:]:
    if not t.endswith("| ok |"): say("      " + t)
res("vowels on their notes", not late, "every syllable's vowel, or the l/r/w/y before it, starts on its note" if not late else "not on the note: " + ", ".join(late))
say("      long words, as sung (the build's key):"); [say(x) for x in polys]

N = [v for v in V if v["kind"] != "breath"]; long, lone, mx = [], [], 0
for i, v in enumerate(N):
    s = v["dur_q"] * spq; mx = max(mx, s); a, b = (N[i - 1] if i else None), (N[i + 1] if i + 1 < len(N) else None); end = b is None or b["line"] != v["line"]
    gap = lambda x, y: y["onset_q"] - x["onset_q"] - x["dur_q"] > .1
    if s > (1.2 if end else 1.0) + 1e-6: long.append(f"line {v['line'] + 1} {v['syllable']} {s:.2f} s")
    if (a is None or gap(a, v)) and b and (gap(v, b) or b["dur_q"] > 3 * v["dur_q"] + 1e-6): lone.append(f"line {v['line'] + 1} {v['syllable']} {s:.2f} s")
res("syllable lengths", not long, f"{len(N)} sung notes, longest {mx:.2f} s" + (": " + ", ".join(long) if long else ""))
res("lone short syllables", not lone, ", ".join(lone) or "none")

J = json.loads((R / f"guides/{n}_d_acc-texture.json").read_text()); first = J["first_note_s"]
o = subprocess.run([sys.executable, str(F / "diagnosis_recall/dropouts.py"), str(R / f"guides/{n}_d_acc-texture_full_guide.flac")], capture_output=True, text=True, check=True).stdout.strip()
drops = [x for x in re.findall(r"([\d.]+)-([\d.]+)s", o) if float(x[1]) > first]
res("dropouts", o.endswith("none") or not drops, f"{o} (first sung note {first:.2f} s)")
c = J["clearance"]; res("clearance gate", c["pass"], "; ".join(f"{k}: median {b['median_db']} dB, under margin {b['share_under']:.1%}" for k, b in c["bands"].items()) + f"; allowed {c['max_share']:.0%} {c['reason']}")
vs = json.loads((B / "logs/vocal.json").read_text()); say(f"      voice: {vs['phonemizer'].split('.')[-1]}, {vs['voice_settings']['singer']}, curves {vs['voice_settings']['curves']}, note_exp {vs['voice_settings']['note_exp']}, pitch model {vs['voice_settings'].get('load_rendered_pitch')}; hints {sorted(set(vs['hints_sent'].values()))}")
say(f"GUIDE {n}: " + ("all pass" if not bad else "FAIL: " + ", ".join(bad)))
(R / f"results/guide_check_{n}.txt").write_text("\n".join(out) + "\n", encoding="utf-8"); sys.exit(bool(bad))

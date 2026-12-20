"""Probe for scripts/music_spec/ace_lyrics.py edge cases (review 2026-12-20).
Run: cd repo && uv run --no-project python -I exp_output/ace_stress/review/probe_ace_lyrics.py
"""
import sys, unicodedata, glob
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import ace_lyrics as L

def ref_clean(l):  # run_generation.umka_lyrics per-line cleaning
    return l.replace("+", "").replace("-", "").replace(" — ", " - ").strip()

def ref_file(text):
    out = []
    for l in text.splitlines():
        if not l.strip() or l.startswith(("#", "lang:")):
            continue
        if l.startswith("["):
            if out: out.append("")
            out.append(l.strip()); continue
        out.append(ref_clean(l))
    return "\n".join(out)

def show(label, got): print(f"{label:55s} -> {got!r}")

print("== tokens the regex does not match (fallback keeps '-') ==")
for line in ["Ум-ка…Ум-ка", "до’-ма", "don’t a-l+ive", "сло-во/де-ло", "т-с", "1-2", "(Ум-ка)", "Ум-ка!»", "Ум-ка,—", "сл+о-",
             "«Ум-ка»,", "-", "x - y", "Ум-ка  зд+есь", "  — д+а-же"]:
    got = L.convert_line(line, "plain"); ref = ref_clean(line)
    show(f"plain {line!r} (ref {ref!r})", got + ("" if got == ref else "   <-- DIFF"))
    show(f"acute {line!r}", L.convert_line(line, "acute"))

print("\n== mark_word ==")
for core, mode in [("з+амок","acute"),("за-м+ок","acute"),("по-+ют","acute"),("на-+ут-ро","acute"),("на-+ут-ро","lengthen"),
                   ("+ев-ery","acute"),("+ev-ery","acute"),("Ch+o-pin","acute"),("rh+y-thm","acute"),("sm+all","acute"),
                   ("+Um-ka's","acute"),("ЗА-М+ОК","acute"),("ЗА-М+ОК","lengthen"),("за-м+ок","lengthen")]:
    try: show(f"mark_word({core!r},{mode})", L.mark_word(core, mode))
    except Exception as e: show(f"mark_word({core!r},{mode})", f"RAISES {e}")

print("\n== '+' on a consonant / end, monosyllable vs polysyllable ==")
for core in ["з+", "м+г", "за-мок+", "за+-мок", "з+а-м+ок"]:
    for mode in ("plain","acute"):
        try: show(f"mark_word({core!r},{mode})", L.mark_word(core, mode))
        except Exception as e: show(f"mark_word({core!r},{mode})", f"RAISES {e}")

print("\n== NFD input (ё as е+U+0308) ==")
nfd = unicodedata.normalize("NFD", "прос-н+ёт-ся")
for mode in ("plain","acute","lengthen"):
    got = L.mark_word(nfd, mode)
    show(f"NFD прос-н+ёт-ся {mode}", f"{got} {[hex(ord(c)) for c in got if unicodedata.combining(c)]}")
nfdй = unicodedata.normalize("NFD", "мой-к+а")
show("NFD мой-к+а acute (is й recomposed? plain isn't)", (L.mark_word(nfdй,"acute"), L.mark_word(nfdй,"plain")==unicodedata.normalize('NFC','мойка')))

print("\n== only= ==")
show("only=set() acute (expect nothing marked?)", L.convert_line("за-м+ок го-р+е", "acute", only=set()))
show("only={'Умка'} on «+Ум-ка»", L.convert_line("«+Ум-ка»", "acute", only={"Умка"}))
show("only={\"umka's\"} on +Um-ka's", L.convert_line("+Um-ka's", "acute", only={"umka's"}))
show("only={'umka'} on +Um-ka's", L.convert_line("+Um-ka's", "acute", only={"umka"}))
show("only={'замо́к'} (acute in selector)", L.convert_line("за-м+ок", "acute", only={"замо\u0301к"}))
show("only='замок' (str, not set)", L.convert_line("за-м+ок м+ок", "acute", only="замок"))

print("\n== NFC Latin composition ==")
for core in ["mu-s+e-um", "+o-pen", "+Um-ka", "rh+y-thm"]:
    w = L.mark_word(core, "acute"); show(core, f"{w} has_U+0301={chr(0x301) in w}")

print("\n== real files: plain parity with run_generation + all modes run ==")
for f in sorted(glob.glob(str(REPO / "data/song_spec/lyrics/umka*.txt"))):
    t = Path(f).read_text(encoding="utf-8")
    ok = L.to_ace_lyrics(t, "plain") == ref_file(t)
    errs = []
    for m in L.MODES:
        try: L.to_ace_lyrics(t, m)
        except Exception as e: errs.append(f"{m}: {e}")
    unmatched = [tok for l in t.splitlines() if l.strip() and not l.startswith(("#","lang:","[")) for tok in l.split()
                 if not L._TOKEN.match(tok) and tok not in ("—",)]
    print(Path(f).name, "plain==ref:", ok, "errors:", errs or "none", "unmatched tokens:", unmatched)

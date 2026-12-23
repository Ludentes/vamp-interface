"""Does the recogniser hear the words the song cannot lose? English takes are scored by Whisper alone (the harness runs GigaAM
for Russian), so a miss is a reason to listen, not a verdict; and 'umka' heard does not say whether it was OOM-ka or UM-ka.
SPELLINGS: other ways Whisper wrote the name in our earlier covers.
Usage: key_words.py RESULTS_DIR CELL WORD[,WORD...]   prints per seed: W = heard, w = in another spelling, - = not."""
import json, re, sys
SPELLINGS = {"umka": {"umkas", "oomka", "oomkas", "omka", "unka", "unca", "umca", "onka", "ongka", "umga", "humka"}}
for s in range(1, 9):
    d = json.load(open(f"{sys.argv[1]}/harness/{sys.argv[2]}_s{s}.json"))["dims"]["intelligibility"]; hyp = d["asr"]["whisper"].get("hyp") or ""
    h = set(re.findall(r"\w+", hyp.lower().replace("'", ""))); mark = lambda w: "W" if w in h else "w" if h & SPELLINGS.get(w, set()) else "-"
    print(f"{sys.argv[2]}_s{s} recall {d['word_recall']:.2f}", " ".join(f"{w}:{mark(w)}" for w in sys.argv[3].lower().split(",")), "| end:", " ".join(hyp.split()[-7:]))

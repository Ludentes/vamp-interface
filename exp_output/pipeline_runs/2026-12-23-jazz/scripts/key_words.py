"""Do both recognisers hear the words the song cannot lose? Word recall counts a lost name like any other word.
Usage: key_words.py RESULTS_DIR CELL WORD[,WORD...]   prints per seed: G/W = heard by GigaAM / Whisper, - = not."""
import json, re, sys
for s in range(1, 9):
    d = json.load(open(f"{sys.argv[1]}/harness/{sys.argv[2]}_s{s}.json"))["dims"]["intelligibility"]; a = d["asr"]
    h = [set(re.findall(r"\w+", (a[k].get("hyp") or "").lower())) for k in ("gigaam", "whisper")]
    print(f"{sys.argv[2]}_s{s} recall {d['word_recall']:.2f}", " ".join(f"{w}:{'G' if w in h[0] else '-'}{'W' if w in h[1] else '-'}" for w in sys.argv[3].split(",")), "| end:", " ".join(a["gigaam"]["hyp"].split()[-7:]), "/", " ".join(a["whisper"]["hyp"].split()[-5:]))

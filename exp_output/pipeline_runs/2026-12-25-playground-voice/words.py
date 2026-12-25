"""Words heard in the voice alone: old stems against new. Decode the stems to WAV first. Usage (repo root):
bash scripts/music_eval/uvrun.sh python .../words.py OLD_SONGS_DIR NEW_SONGS_DIR"""
import difflib, re, sys
from pathlib import Path
sys.path.insert(0, ".")
from scripts.music_eval import asr, audio
from scripts.music_eval.textnorm import normalise, recall

A = "exp_output/fundamentals_acceptance/"
LYRICS = {("umka-jazz", 0): A + "jazz_rewrite/umka_jazz_v6.ru.txt", ("umka-jazz", 1): A + "jazz_rewrite/umka_jazz_v6.ru.txt",
          ("umka-jazz-en", 0): A + "jazz_en/umka_jazz_en_v2.en.txt", ("umka-jazz-en", 1): A + "jazz_en/umka_jazz_en_v3b.en.txt"}

def words(path, lang):
    lines = [l for l in Path(path).read_text().splitlines() if l and not l.startswith(("#", "[", "lang"))]
    text = re.sub(r"(?<=\w)-(?=[\w+])|\+", "", " ".join(lines))
    return normalise(text, lang)

for song, lang in (("umka-jazz", "ru"), ("umka-jazz-en", "en")):
    for variant in ("original", "square", "open-end"):
        for new in (0, 1):
            x = audio.load(f"{sys.argv[1 + new]}/{song}/{variant}_voice.wav", 16000)
            x44 = audio.load(f"{sys.argv[1 + new]}/{song}/{variant}_voice.wav")
            chunks = audio.asr_chunks(audio.vocal_segments(x44), len(x44) / audio.SR)      # the bench's own cutting
            ref, said = words(LYRICS[song, new], lang), []
            for backend in (("gigaam", "whisper") if lang == "ru" else ("whisper",)):
                hyp = asr.transcribe(x, chunks, lang, backend)["words"]
                m = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
                lost = [" ".join(ref[a:b]) for t, a, b, _, _ in m.get_opcodes() if t in ("replace", "delete")]
                said.append(f"{backend} {recall(ref, hyp):.2f}, lost: {', '.join(lost)}")
            print(f"{song:13} {variant:9} {'CHiAKi' if new else 'Awata '} | " + " | ".join(said), flush=True)

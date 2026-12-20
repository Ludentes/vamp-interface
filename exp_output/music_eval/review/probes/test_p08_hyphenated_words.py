"""PROBE (FAILS = latent bug): lyric_lines deletes every intra-word hyphen as a syllable mark, so a real hyphenated
word in a plain lyric file (RU 'кто-то', 'по-моему'; EN 'new-year') becomes one token ('ктото') while normalise()
splits the ASR's 'кто-то' into two: the word can never be recalled. Current Umka lyric files have no such words."""
from scripts.music_eval.textnorm import lyric_lines, normalise, recall


def test_real_hyphen_word_recallable(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("кто-то ждёт меня\n", encoding="utf-8")
    ref = [w for ln in lyric_lines(p) for w in normalise(ln, "ru")]
    hyp = normalise("кто-то ждёт меня", "ru")      # what Whisper prints
    assert recall(ref, hyp) == 1.0, (ref, hyp)

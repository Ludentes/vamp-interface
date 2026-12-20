"""PROBE (FAILS = bug): batch mode reuses <label>.json when audio sha256 and VERSION match, ignoring the row's
lang / lyrics / score (and --asr). Adding lyrics or a score MIDI to the CSV, or fixing lang, silently keeps the
stale result (no intelligibility / melody, gates computed on the old inputs)."""
import csv, json
from scripts.music_eval import evaluate as E


def _res(audio, lang, lyrics, score):
    return {"file": audio, "sha256": E.sha256(audio), "lang": lang, "lyrics": lyrics, "score": score,
            "version": E.VERSION, "dims": {"artifacts": {"click_times": []}, "structure": {}},
            "gates": {"checks": {}, "failed": []}, "seconds": 0}


def test_changed_lyrics_column_triggers_reevaluation(tmp_path, monkeypatch):
    audio = tmp_path / "a.wav"; audio.write_bytes(b"RIFF fake audio bytes")
    lyr = tmp_path / "l.txt"; lyr.write_text("hello world\n")
    out = tmp_path / "out"; out.mkdir()
    # previous run: no lyrics
    (out / "s1.json").write_text(json.dumps(_res(str(audio), "en", None, None)))
    calls = []
    monkeypatch.setattr(E, "evaluate", lambda audio, lang, lyrics, score, asr, aes: calls.append(lyrics) or
                        _res(audio, lang, lyrics, score))
    lst = tmp_path / "b.csv"
    with open(lst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["label", "audio", "lang", "lyrics", "score"])
        w.writerow(["s1", str(audio), "en", str(lyr), ""])
    E.main(["--batch", str(lst), "--out-dir", str(out), "--no-aesthetics"])
    assert calls == [str(lyr)], "stale JSON reused although the lyrics input changed"

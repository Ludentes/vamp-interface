"""Melody-path test material: two cover guides per language that differ only in where each word's accent falls.

  right  the lexically stressed syllable of every polysyllabic word gets the long (dotted-quarter) and higher note;
  wrong  the long, high note goes to an unstressed syllable instead (2-syllable words swap; 3-syllable words move it
         to another syllable); the lyric '+' marks are moved the same way, so CHiAKi's vowel reduction is consistently
         wrong too (за́мок sung as замо́к with [a] in the first syllable).
Line rhythm in eighths: accented syllable 3, other syllables 1, content monosyllable 2, function word 1; the multiset
of durations per word is the same in both guides, so the line length and the beat count are identical.

Writes, per language and guide (exp_output/ace_stress/guides/):
  draft  symbolic_head/data/stress_guides/<lang>_<g>.abc + .lyrics.json, lyric file symbolic_head/data/.../<lang>_<g>.txt
then runs the HEAD snapshot of the symbolic build (exp_output/ace_stress/symbolic_head, git archive of HEAD, so the
live scripts/music_symbolic edited by another agent is untouched) for the stages score -> tempo (flat) -> vocal
(OpenUtau + CHiAKi). The Pianist-Transformer perform stage is skipped: the flat tempo needs only the score MIDI,
copied to piano_mapped.mid. Then mixes the dry vocal with a steady pad + bass + 8th-note arpeggio into the guide
<lang>_<g>.flac (48 kHz stereo) and writes <lang>_<g>_score.json for the probe validation.
Usage: python make_cover_guides.py [--langs ru,en] [--skip-build]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SNAP = ARCH / "symbolic_head"
GUIDES = ARCH / "guides"
BPM = 65
SR = 48000

# (syllables, stressed index or None for a function word, wrong index); a content monosyllable has stress 0.
RU = [
    [(["Ум", "ка"], 0, 1), (["смот", "рит"], 0, 1), (["на"], None, None), (["эк", "ран"], 1, 0)],
    [(["яр", "ко"], 0, 1), (["све", "тят", "ся"], 0, 1), (["ог", "ни"], 1, 0)],
    [(["ти", "хо"], 0, 1), (["те", "ле", "фон"], 2, 0), (["зво", "нит"], 1, 0)],
    [(["на"], None, None), (["две", "ри"], 1, 0), (["ви", "сит"], 0, 1), (["за", "мок"], 1, 0)],
    [(["ста", "рый"], 0, 1), (["за", "мок"], 0, 1), (["на"], None, None), (["го", "ре"], 1, 0)],
    [(["ут", "ром"], 0, 1), (["му", "зей"], 1, 0), (["прос", "нёт", "ся"], 1, 2)],
]
EN = [
    [(["I"], None, None), (["found"], 0, 0), (["a"], None, None), (["rec", "ord"], 0, 1), (["in"], None, None),
     (["the"], None, None), (["hall"], 0, 0)],
    [(["we"], None, None), (["will"], None, None), (["re", "cord"], 1, 0), (["the"], None, None), (["night"], 0, 0)],
    [(["the"], None, None), (["old"], 0, 0), (["mu", "se", "um"], 1, 0), (["sleeps"], 0, 0)],
    [(["a"], None, None), (["pres", "ent"], 0, 1), (["for"], None, None), (["the"], None, None), (["bear"], 0, 0)],
    [(["I"], None, None), (["pre", "sent"], 1, 0), (["the"], None, None), (["mor", "ning"], 0, 1), (["light"], 0, 0)],
    [(["Um", "ka"], 0, 1), (["waits"], 0, 0), (["be", "side"], 1, 0), (["the"], None, None), (["door"], 0, 0)],
]
RU_VOW = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
EN_VOW = set("aeiouyAEIOUY")
# 2 bars per line: chord per bar; (low tone, high tone) MIDI per chord for unaccented / accented syllables
CHORDS = {"ru": ["Am", "Dm", "G", "C", "F", "Dm", "E", "Am", "Am", "Dm", "E", "Am"],
          "en": ["C", "Am", "F", "G", "C", "Em", "F", "G", "Am", "F", "G", "C"]}
TONES = {"Am": (64, 69), "Dm": (65, 69), "G": (62, 67), "C": (64, 67), "F": (65, 69), "E": (64, 68), "Em": (64, 67)}
KEY = {"ru": "Am", "en": "C"}
NAMES = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"]


def abc_pitch(m: int) -> str:
    name = NAMES[m % 12]
    octv = m // 12 - 1
    if octv >= 5:
        return name[:-1] + name[-1].lower() + "'" * (octv - 5)
    return name + "," * (4 - octv)


def mark(sylls, stress, lang):
    """Lyric-file word: '-' between syllables, '+' before the vowel of the stressed syllable."""
    if stress is None:
        return "".join(sylls)
    vow = RU_VOW if lang == "ru" else EN_VOW
    out = []
    for i, s in enumerate(sylls):
        if i == stress:
            j = next(k for k, c in enumerate(s) if c in vow)
            s = s[:j] + "+" + s[j:]
        out.append(s)
    return "-".join(out)


def build_material(lang: str, guide: str):
    lines = RU if lang == "ru" else EN
    chords = CHORDS[lang]
    abc_bars, side_lines, lyr_lines = [], [], []
    for li, words in enumerate(lines):
        events = []   # (dur_eighths, accented, syllable)
        lyr_words = []
        for sylls, st, wr in words:
            acc = st if guide == "right" else wr
            lyr_words.append(mark(sylls, acc, lang))
            for si, s in enumerate(sylls):
                if len(sylls) == 1:
                    d = 2 if st is not None else 1
                    events.append((d, st is not None, s))
                else:
                    events.append((3 if si == acc else 1, si == acc, s))
        total = sum(d for d, _, _ in events)
        assert total <= 15, (lang, li, total)
        lyr_lines.append(" ".join(lyr_words) + ",")
        side_lines.append(" ".join(s.lower() for _, _, s in events))
        # lay out into 2 bars of 8 eighths, splitting notes across the barline with ties
        bar_txt = ["", ""]
        pos = 0
        for d, acc, s in events:
            bar = pos // 8
            ch = chords[2 * li + bar]
            p = TONES[ch][1 if acc else 0]
            left = d
            while left:
                bar = pos // 8
                room = 8 - pos % 8
                take = min(left, room)
                if take not in (1, 2, 3, 4, 6, 8):
                    take = 2 if take > 2 else 1
                left -= take
                bar_txt[bar] += abc_pitch(p) + (str(take) if take != 1 else "") + ("-" if left else "")
                pos += take
        while pos < 16:
            bar = pos // 8
            room = 8 - pos % 8
            take = max(t for t in (1, 2, 4, 8) if t <= room)
            bar_txt[bar] += f"z{take if take != 1 else ''}"
            pos += take
        abc_bars.append(f'"{chords[2 * li]}"{bar_txt[0]}|"{chords[2 * li + 1]}"{bar_txt[1]}|')
    head = (f"X:1\nT:\nM:4/4\nL:1/8\nQ:1/4={BPM}\n"
            'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
            'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
            f"K:{KEY[lang]}\n% intro\nV: Vocal\n\"{chords[0]}\"z8|\"{chords[0]}\"z8|\nV: Ins\nZ2|\n% verse\n")
    body = ""
    for i in range(0, len(abc_bars), 2):
        body += "V: Vocal\n" + "".join(abc_bars[i:i + 2]) + "\nV: Ins\nZ4|\n"
    tail = f"% outro\nV: Vocal\n\"{chords[-1]}\"z8|\"{chords[-1]}\"z8|\nV: Ins\nZ2|\n"
    return head + body + tail, side_lines, lyr_lines


def write_drafts(lang, guide):
    d = SNAP / "data/stress_guides"
    d.mkdir(parents=True, exist_ok=True)
    abc, side, lyr = build_material(lang, guide)
    name = f"{lang}_{guide}"
    (d / f"{name}.abc").write_text(abc, encoding="utf-8")
    lyr_path = d / f"{name}.txt"
    lyr_path.write_text(f"# ACE stress test cover guide ({guide} accents)\nlang: {lang}\n[verse]\n" + "\n".join(lyr) + "\n",
                        encoding="utf-8")
    (d / f"{name}.lyrics.json").write_text(json.dumps(
        {"lyrics": str(lyr_path.relative_to(SNAP)), "aligned_by": "make_cover_guides.py", "lines": side},
        ensure_ascii=False, indent=1), encoding="utf-8")
    return d / f"{name}.abc", lyr_path


def run_build(abc: Path, out: Path):
    env = dict(os.environ)
    py = ["uv", "run", "--no-project", "--python", "3.12", "--with", "music21", "--with", "numpy", "--with",
          "pronouncing", "--with", "miditoolkit", "--with", "mido", "--with", "librosa", "--with", "soundfile",
          "--with", "pedalboard", "--with", "pyloudnorm", "--with", "scipy", "python", "-m", "scripts.music_symbolic.build",
          str(abc), "--out", str(out), "--tempo", "flat", "--transpose", "0"]
    log = open(out.parent / f"{out.name}.build.log", "a")
    subprocess.run(py + ["--to", "score"], cwd=SNAP, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    shutil.copy(out / "midi/piano_score.mid", out / "midi/piano_mapped.mid")   # perform skipped (flat tempo)
    subprocess.run(py + ["--from", "tempo", "--to", "vocal"], cwd=SNAP, env=env, check=True, stdout=log,
                   stderr=subprocess.STDOUT)


def tone(f, n, kind):
    t = np.arange(n) / SR
    if kind == "pad":
        y = sum(np.sin(2 * np.pi * f * k * t * (1 + 0.002 * (k % 2))) / k ** 1.5 for k in range(1, 6))
        a = np.minimum(1, t / 0.15) * np.minimum(1, (n / SR - t) / 0.2)
    else:
        y = sum((0.6 ** (k - 1)) * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (2.0 + 1.5 * k)) for k in range(1, 6))
        a = np.minimum(1, t / 0.004)
    return y * a


CH_NOTES = {"Am": [57, 60, 64], "Dm": [62, 65, 69], "G": [55, 59, 62], "C": [48 + 12, 64, 67], "F": [53, 57, 60],
            "E": [52, 56, 59], "Em": [52, 55, 59]}


def accompaniment(chords, total_s):
    beat = 60 / BPM
    n = int(total_s * SR)
    y = np.zeros(n)
    bars = [chords[0], chords[0]] + chords + [chords[-1], chords[-1]]
    for bi, ch in enumerate(bars):
        t0 = bi * 4 * beat
        notes = CH_NOTES[ch]
        hz = [440 * 2 ** ((m - 69) / 12) for m in notes]
        i0, L = int(t0 * SR), int(4 * beat * SR)
        if i0 >= n:
            break
        L = min(L, n - i0)
        for f in hz:
            y[i0:i0 + L] += 0.05 * tone(f / 2, L, "pad")
        for b in (0, 2):     # bass on beats 1 and 3
            j = int((t0 + b * beat) * SR)
            if j < n:
                m = min(int(2 * beat * SR), n - j)
                y[j:j + m] += 0.25 * tone(hz[0] / 4, m, "pluck")
        for k in range(8):   # 8th-note arpeggio
            j = int((t0 + k * beat / 2) * SR)
            if j < n:
                m = min(int(beat * SR), n - j)
                y[j:j + m] += 0.08 * tone(hz[k % 3] * (2 if k % 4 == 3 else 1), m, "pluck")
    return y


def mix_guide(lang, guide, out: Path):
    import librosa
    import soundfile as sf
    v, s = sf.read(out / "audio/vocal_dry.wav", always_2d=True)
    v = librosa.resample(v.mean(1), orig_sr=s, target_sr=SR)
    total = len(v) / SR + 1.0
    acc = accompaniment(CHORDS[lang], total)
    v = np.pad(v, (0, len(acc) - len(v)))
    rv = np.sqrt(np.mean(v[np.abs(v) > 1e-4] ** 2)) if np.any(np.abs(v) > 1e-4) else 1
    ra = np.sqrt(np.mean(acc ** 2)) + 1e-9
    acc *= rv / ra * 10 ** (-8 / 20)          # accompaniment 8 dB under the vocal
    y = v + acc
    y = y / np.abs(y).max() * 0.89
    f = GUIDES / f"{lang}_{guide}.flac"
    sf.write(f, np.stack([y, y], 1), SR)
    return f, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="ru,en")
    ap.add_argument("--skip-build", action="store_true")
    a = ap.parse_args()
    GUIDES.mkdir(exist_ok=True)
    (GUIDES / ".gitignore").write_text("*.wav\n*.flac\n*.mp3\n*.ogg\n*.npz\n")
    for lang in a.langs.split(","):
        for guide in ("right", "wrong"):
            abc, lyr = write_drafts(lang, guide)
            out = GUIDES / f"build_{lang}_{guide}"
            if not a.skip_build:
                out.mkdir(parents=True, exist_ok=True)
                run_build(abc, out)
            f, total = mix_guide(lang, guide, out)
            meta = {"lang": lang, "guide": guide, "bpm": BPM, "keyscale": "A minor" if lang == "ru" else "C major",
                    "seconds": round(total, 2), "guide_flac": str(f), "vocal_wav": str(out / "audio/vocal_dry.wav"),
                    "score_log": str(out / "logs/score.json"), "lyrics": str(lyr), "abc": str(abc),
                    "probe_lyrics_right": str(SNAP / f"data/stress_guides/{lang}_right.txt")}
            (GUIDES / f"{lang}_{guide}_score.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
            print(lang, guide, f, total, flush=True)


if __name__ == "__main__":
    main()

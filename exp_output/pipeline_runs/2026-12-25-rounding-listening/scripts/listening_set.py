"""Blind set: six songs, per song three clips of one seed; two are the same rounding, one is the other. Equal loudness.
Seeds were fixed before looking at any score: set 1 = seed 2, set 2 = seed 5. The key goes to results/, not next to the sound."""
import json, random, re, subprocess
from pathlib import Path
import mido
P = Path("exp_output/pipeline_runs"); L = P / "2026-12-25-rounding-listening"; M = P / "2026-12-25-rounding-many-songs"; OUT = Path("exp_output/fundamentals_acceptance/listen_2026-12-25_rounding")
KT, RW, GS = "2026-12-25-known-tunes", "2026-12-24-rewrite", "2026-12-25-genre-scan"
SONGS = {"blues": (RW, "bl_new", L / "takes/bl_authors"), "jazz_english": (RW, "en_v3b", M / "takes/ours_clip_en_v3b"), "korobeiniki_rock": (KT, "korob_rock", M / "takes/ours_clip_korob_rock"),
         "ode_pop": (KT, "ode_pop", M / "takes/ours_clip_ode_pop"), "auld_rock": (KT, "auld_rock", M / "takes/ours_clip_auld_rock"), "bossa": (GS, "h_bossa", M / "takes/ours_clip_h_bossa")}
load = lambda f: json.loads(Path(f).read_text())
def window(midi, seconds):
    """From just before the first sung note to the longest rest that ends the clip after 14 to 24 s."""
    t, on, notes = 0, {}, []
    for e in mido.MidiFile(midi):
        t += e.time
        if e.type == "note_on" and e.velocity: on[e.note] = t
        elif e.type in ("note_off", "note_on") and e.note in on: notes.append((on.pop(e.note), t))
    notes.sort(); a = max(0, notes[0][0] - .4)
    gap, end = max((s2 - e1, e1) for (_, e1), (s2, _) in zip(notes, notes[1:] + [(seconds, 0)]) if 14 <= e1 - a <= 24)
    return round(a, 2), round(min(end + min(gap, .5) * .8 + .1, seconds), 2)
def clip(src, dst, a, b, lead):
    cut = f"atrim={a}:{b},asetpts=PTS-STARTPTS,afade=t=in:d=0.05,afade=t=out:st={b - a - .25:.2f}:d=0.25"
    m = subprocess.run(["ffmpeg", "-hide_banner", "-i", src, "-af", cut + ",loudnorm=I=-18:TP=-1.5:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    i = float(json.loads(m[m.rindex("{"):m.rindex("}") + 1])["input_i"])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-af", f"{cut},volume={-18 - i:.2f}dB,alimiter=limit=0.89:level=false,adelay={lead}:all=1,asetpts=N/SR/TB", "-map_metadata", "-1", "-ar", "48000", "-b:a", "192k", str(dst)], check=True)
rng, key = random.Random("rounding 2026-12-25"), {}
for n, seed in ((1, 2), (2, 5)):
    order = list(SONGS); rng.shuffle(order); twice = ["ours", "authors"] * 3; rng.shuffle(twice)       # each rounding is the doubled one in three songs
    for i, (song, double) in enumerate(zip(order, twice), 1):
        run, cell, new = SONGS[song]; old = load(P / run / f"takes/{cell}_s{seed}.json"); src = {"ours": old["audio"], "authors": load(f"{new}_s{seed}.json")["audio"]}
        a, b = window(old["score_midi"], old["seconds"]); arms = [double, double, "authors" if double == "ours" else "ours"]; rng.shuffle(arms)
        d = OUT / f"set_{n}"; d.mkdir(parents=True, exist_ok=True)
        for x, arm in zip("ABC", arms): clip(src[arm], d / f"{i}_{song}_{x}.mp3", a, b, rng.randrange(150, 450))   # the lead differs, so equal files do not give the repeat away
        key[f"set_{n}/{i}_{song}"] = dict(zip("ABC", arms), seed=seed, window=[a, b])
(L / "results/listening_key.json").write_text(json.dumps(key, indent=1))

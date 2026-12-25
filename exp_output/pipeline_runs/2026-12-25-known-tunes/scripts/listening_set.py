"""Blind set: the first-ranked take of each tune and caption, one hidden repeat, equal loudness. The answer key goes to results/, not next to the sound."""
import json, random, re, subprocess
from pathlib import Path
K = Path("exp_output/pipeline_runs/2026-12-25-known-tunes"); G = Path("exp_output/pipeline_runs/2026-12-25-genre-scan")
OUT = Path("exp_output/fundamentals_acceptance/listen_2026-12-25_known_tunes"); A, B = OUT / "1_songs", OUT / "2_what_the_generator_was_given"
for d in (A, B): d.mkdir(parents=True, exist_ok=True)
def mp3(src, dst):
    m = subprocess.run(["ffmpeg", "-hide_banner", "-i", src, "-af", "loudnorm=I=-16:TP=-1.5:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    j = json.loads(m[m.rindex("{"):m.rindex("}") + 1])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-af", f"volume={-16 - float(j['input_i']):.2f}dB,alimiter=limit=0.84:level=false", "-map_metadata", "-1", "-ar", "48000", "-b:a", "192k", str(dst)], check=True)
items = []
for tune in ("korob", "ode", "auld", "quick"):
    for cap in ("pop", "rock"):
        tag = re.search(r"^\| (\w+_s\d) ", (K / f"results/rank_{tune}_{cap}.md").read_text(), re.M).group(1)
        t = json.loads(((G if tune == "quick" else K) / f"takes/{tag}.json").read_text()); items.append((tune, cap, tag, t["audio"]))
        if cap == "pop": mp3(t["guide_audio"], B / f"{tune}.mp3")
rng = random.Random(20261225)
while True:
    order = items + [rng.choice(items)]; rng.shuffle(order)
    if all(a[0] != b[0] for a, b in zip(order, order[1:])): break
key = []
for i, (tune, cap, tag, src) in enumerate(order, 1): mp3(src, A / f"{i}.mp3"); key.append(f"{i}: {tag} ({tune}, {cap})")
(K / "results/listening_answers.txt").write_text("\n".join(key) + "\n")

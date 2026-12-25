"""Lead sheets -> drafts/<name>.abc for build_voice.sh. Usage (repo root): .venv-music/bin/python .../prepare.py"""
import json, re
from pathlib import Path
import sys
R = Path(__file__).resolve().parents[1]; REPO = R.parents[2]; sys.path.insert(0, str(REPO))
from playground.pipeline import lesson_leads as LL
from scripts.music_spec.compose import build
from scripts.music_spec.lyrics import *  # noqa
def put(name, text):
    (R / f"drafts/{name}.lead").write_text(text); abc, side = build(text)
    (R / f"drafts/{name}.abc").write_text(abc); (R / f"drafts/{name}.lyrics.json").write_text(json.dumps(side, ensure_ascii=False, indent=1))
SUNG = ("major", "straight", "no-motif", "same-middle", "wrong-stress")      # the two phrase ends reuse voices we have
jobs = []
for song, lang, tr in (("umka-jazz", "ru", -3), ("umka-jazz-en", "en", -3), ("umka-blues", "ru", 0), ("umka-blues-en", "en", 0)):
    for v, text in LL.leads(song).items():
        if "jazz" in song and v not in SUNG: continue
        name = f"{'jazz' if 'jazz' in song else 'blues'}_{lang}_{v.replace('-', '_')}"
        put(name, text); jobs.append(f"{name} {lang} {tr} {'straight' if v == 'straight' else 'natural'}")
ru = (REPO / "exp_output/pipeline_runs/2026-12-25-genre-scan/drafts/scan.lead").read_text()
words = [w for l in (R / "lyrics/scan.en.txt").read_text().splitlines() if l and l[0] not in "#[" and not l.startswith("lang")
         for w in re.findall(r"[a-z']+", l.lower().replace("+", ""))]
it = iter(words)
en = re.sub(r"(?m)(?<=\s)[^\s:~]+(?=:[A-G]\d:)|^[^\s:~]+(?=:[A-G]\d:)", lambda m: next(it), ru.replace(
    "exp_output/pipeline_runs/2026-12-25-genre-scan/lyrics/scan.ru.txt", str((R / "lyrics/scan.en.txt").relative_to(REPO))))
assert next(it, None) is None
put("scan_en", en); jobs.append("scan_en en 0 natural")
(R / "scripts/jobs.txt").write_text("\n".join(jobs) + "\n"); print(len(jobs), "jobs")

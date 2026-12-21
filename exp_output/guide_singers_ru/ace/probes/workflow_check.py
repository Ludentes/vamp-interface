"""Reuse check: does this archive's driver send the same workflow as the stored Awata takes?
Builds workflows with scripts/run_cover.workflow for the Awata pexp60fixvib guide at K=2 and K=3, seeds 1-4, and diffs
them against the stored takes: K=2 = exp_output/guide_pitch_ru (A0 of the spike), K=3 = exp_output/spike_no_voice A0K3.
Also diffs the Oktyabrina workflows against the Awata ones (expected: only the guide audio and paths differ).
Expected diffs for reuse: node 10 guide audio staging path (subfolder only, same file hash), node 8 output prefix,
node 9 AAS save path. Anything else means re-run.
Usage: python3 workflow_check.py > ../results/workflow_check.txt"""
import argparse, json, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]
REPO = A.parents[2]
sys.path.insert(0, str(A / "scripts"))
import run_cover as RC  # noqa: E402
AW = REPO / "exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_full.json"
OKB = REPO / "exp_output/guide_singers_ru/guides/v3b_ru_c1f_okt_pexp60vib_var_full.json"
STORED = {2: (REPO / "exp_output/guide_pitch_ru/takes", "v3b_ru_c1f_pexp60fixvib_full_ru_acute_capA_dry_cs1.00_ns2"),
          3: (REPO / "exp_output/spike_no_voice/takes", "A0K3")}
EXPECTED = {"10.inputs.audio", "8.inputs.filename_prefix", "9.inputs.save_path"}


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{p}{k}.")) if isinstance(v, dict) else out.__setitem__(f"{p}{k}", v)
    return out


def wf(guide, k, seed):
    a = argparse.Namespace(guide=str(guide), lyrics="data/song_spec/lyrics/umka.v3b.ru.txt", lang="ru", ace_lang=None,
                           lyric_mode="acute", strength=1.0, caption="capA_dry", timbre_ref=None, source="fsq",
                           noise_start=k, no_aas=False, cell="X")
    return RC.workflow(a, seed, "TAG")


ok = True
import os
os.chdir(REPO)
for k, (d, cell) in STORED.items():
    for seed in range(1, 5):
        mine, meta = wf(AW, k, seed)
        st = json.loads((d / f"{cell}_s{seed}.json").read_text())
        fa, fb = flat(mine), flat(st["workflow"])
        diff = sorted(x for x in set(fa) | set(fb) if fa.get(x) != fb.get(x))
        same_file = Path(str(fa["10.inputs.audio"])).name == Path(str(fb["10.inputs.audio"])).name
        bad = [x for x in diff if x not in EXPECTED]
        ok &= not bad and same_file and meta["lyrics"] == st["lyrics"]
        print(f"K={k} s{seed} vs {d.parent.name}/{cell}: diffs={diff} unexpected={bad} same_guide_file={same_file} "
              f"lyrics_equal={meta['lyrics'] == st['lyrics']} stored_status={st.get('status')}")
for k in (2, 3):
    fa, fb = flat(wf(OKB, k, 1)[0]), flat(wf(AW, k, 1)[0])
    print(f"OkB vs Awata K={k} s1 diffs:", sorted(x for x in set(fa) | set(fb) if fa.get(x) != fb.get(x)))
print("REUSE OK" if ok else "REUSE NOT OK")

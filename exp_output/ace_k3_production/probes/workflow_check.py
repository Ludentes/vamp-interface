"""Reuse check (after exp_output/guide_singers_ru/ace/probes/workflow_check.py): does this archive's driver send the
same workflow as the stored takes it reuses (arms.REUSE)? Builds each workflow with scripts/run_cover.workflow for the
same song, K and seed and diffs it against the stored take's workflow.
Allowed diffs: node 10 guide-audio staging path (only if the staged file the stored take used and the guide audio have
the same sha256), node 8 output prefix, node 9 AAS save path. Lyrics text must be equal. Anything else -> re-run.
If the stored staged copy was cleaned up, the fallback is: guide file last written before the take's JSON.
Usage: python3 workflow_check.py > ../results/workflow_check.txt"""
import argparse, hashlib, json, os, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(A / "scripts"))
import arms as AR  # noqa: E402
import run_cover as RC  # noqa: E402

COMFY_IN = Path("/home/newub/w/ComfyUI/input")
EXPECTED = {"10.inputs.audio", "8.inputs.filename_prefix", "9.inputs.save_path"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{p}{k}.")) if isinstance(v, dict) else out.__setitem__(f"{p}{k}", v)
    return out


def wf(song, k, seed):
    S = AR.SONGS[song]
    a = argparse.Namespace(guide=str(S["guide_json"]), lyrics=str(S["lyrics"]), lang=S["lang"], ace_lang=None,
                           lyric_mode=S["mode"], strength=1.0, caption="capA_dry", timbre_ref=None, source="fsq",
                           noise_start=k, no_aas=False, cell="X")
    return RC.workflow(a, seed, "TAG")


os.chdir(AR.REPO)
ok = True
for arm, seeds in AR.REUSE.items():
    song, k = AR.ARMS[arm]
    g_sha = sha(AR.SONGS[song]["guide_audio"])
    for seed, (d, cell) in sorted(seeds.items()):
        mine, meta = wf(song, k, seed)
        st = json.loads((d / "takes" / f"{cell}_s{seed}.json").read_text())
        fa, fb = flat(mine), flat(st["workflow"])
        diff = sorted(x for x in set(fa) | set(fb) if fa.get(x) != fb.get(x))
        bad = [x for x in diff if x not in EXPECTED]
        staged = COMFY_IN / fb["10.inputs.audio"]
        if staged.exists():
            same_file = sha(staged) == g_sha
        else:  # staged copy cleaned up: accept if the guide file was last written before the take (stage_input only
            # copies the current source, so the take then used this exact file)
            gm, tm = os.path.getmtime(AR.SONGS[song]["guide_audio"]), os.path.getmtime(d / "takes" / f"{cell}_s{seed}.json")
            same_file = f"staged copy gone; guide mtime < take mtime: {gm < tm}" if gm < tm else False
        lyr = meta["lyrics"] == st["lyrics"]
        good = not bad and same_file and lyr and st.get("status") == "success"
        ok &= good
        print(f"{arm} s{seed} vs {d.name}/{cell}: diffs={diff} unexpected={bad} staged_guide_sha_equal={same_file} "
              f"lyrics_equal={lyr} status={st.get('status')} -> {'OK' if good else 'NOT OK'}")
print("REUSE OK" if ok else "REUSE NOT OK")

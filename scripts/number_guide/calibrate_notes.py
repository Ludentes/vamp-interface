"""Does `notes_right` >= 0.75 work as the tune gate? The rule is fixed in docs/research/2026-12-24-measure-repair.md. Reads the separated voices of earlier runs; no ComfyUI.
  bash scripts/music_eval/uvrun.sh python scripts/number_guide/calibrate_notes.py OUT.json"""
import json, statistics as st, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
from scripts.music_eval import pitch as P                 # noqa: E402
from scripts.music_eval.audio import SR, separate, sha256, vocal_segments   # noqa: E402
E = R / "exp_output"; PR = E / "pipeline_runs"; T = 0.75; C = E / "music_eval/cache/f0_v15"; C.mkdir(parents=True, exist_ok=True)
J, B = "2026-12-23-jazz", "2026-12-23-blues"
def harness(d, pat, group): return [(group, p.stem, json.loads(p.read_text())["file"], json.loads(p.read_text())["score"]) for p in sorted((E / d).glob(pat))]
def jobs():
    j = [("accepted", n, *(lambda d: (d["audio"], d["score_midi"]))(json.loads((PR / r / f"takes/{n}.json").read_text()))) for r, n in ((J, "v6d_s7"), (J, "v5sq_s2"), (B, "b3f_s3"), (B, "b3fh_s3"))]
    for s in ("jazz", "blues", "en"): j += [(f"{s} {x[1].split('_')[0]}", *x[1:]) for x in harness(f"number_guide/rounding/{s}/results/harness", "*_s*.json", "")]
    j += harness("ace_ru_cover/results/harness", "v3b_ru_c1f_full_ru_acute_capA_dry_cs1.00_s*.json", "older, K 0") + harness("ace_ru_cover/results/harness", "v3b_ru_c1f_full_ru_acute_capA_dry_cs1.00_ns1_s[1-4].json", "older, K 1") + harness("ace_ru_cover/results/harness", "v3b_ru_c1f_full_ru_acute_capA_dry_cs1.00_ns2_s*.json", "older, K 2"); return [x for x in j if x[3] and Path(x[2]).exists()]
def work(a):
    v, f, N, other = a; m = P.melody(f, N); vm = 69 + 12 * np.log2(f / 440); hit = lambda n: P.note_hits(vm, n, m["global_offset_s"], m["transpose_st"])[0]; g = np.random.default_rng(1); ps = [p for *_, p in N]
    sh = [hit([(a_, b_, int(q)) for (a_, b_, _), q in zip(N, g.permutation(ps))]) for _ in range(20)]; dm = {}
    for share in (.1, .2, .3): dm[share] = [hit([(a_, b_, p + (int(g.choice([-3, -2, -1, 1, 2, 3])) if g.random() < share else 0)) for a_, b_, p in N]) for _ in range(5)]
    w = P.melody(f, other); return v, {k: m[k] for k in ("notes_right", "notes_readable", "notes_right_shuffled", "dtw_kappa", "transpose_st", "global_offset_s")} | {"shuffled_max": max(sh), "other_song": w["notes_right"], "other_song_kappa": w["dtw_kappa"], "damaged": {str(k): round(st.median(x), 3) for k, x in dm.items()}}
if __name__ == "__main__":
    JB = jobs(); jz = P.read_midi_notes([x for x in JB if x[1] == "v6d_s7"][0][3]); bl = P.read_midi_notes([x for x in JB if x[1] == "b3f_s3"][0][3]); A, rep = [], {}
    for g, n, audio, score in JB:
        c = C / f"{sha256(audio)[:16]}.npy"; v = seg = None
        if not c.exists() or g == "accepted": v, _ = separate(audio); seg = vocal_segments(v, SR); np.save(c, P.mask_to_segments(P.f0_track(v, SR)[0], seg))
        f = np.load(c); A.append(((g, n), f, P.read_midi_notes(score), bl if "blues" not in score else jz))
        if g == "accepted": rep[n] = all(np.array_equal(f, P.mask_to_segments(P.f0_track(v, SR)[0], seg), equal_nan=True) for _ in range(4))
    with get_context("spawn").Pool(8) as p: O = p.map(work, A, chunksize=1)
    G = {}; [G.setdefault(k[0], {}).__setitem__(k[1], v) for k, v in O]; acc = G["accepted"]; every = [v for k, d in G.items() if not k.startswith("older") for v in d.values()]; ok = [v for v in every if v["notes_right"] >= T]
    J_ = {"1 repeatable": all(rep.values()), "2 accepted pass": {n: v["notes_right"] for n, v in acc.items()}, "3 wrong tunes, highest": {"shuffled": max(v["shuffled_max"] for v in every), "other song": max(v["other_song"] for v in every)}, "4 damage 30 % now fails": f"{sum(v['damaged']['0.3'] < T for v in ok)} of {len(ok)}"}
    S = {k: {m: round(st.median(v[m] for v in d.values()), 3) for m in ("notes_right", "notes_readable", "dtw_kappa", "other_song")} | {"n": len(d), "pass": sum(v["notes_right"] >= T for v in d.values()), "range": [min(v["notes_right"] for v in d.values()), max(v["notes_right"] for v in d.values())], "damaged": {q: round(st.median(v["damaged"][q] for v in d.values()), 3) for q in ("0.1", "0.2", "0.3")}} for k, d in G.items()}
    Path(sys.argv[1]).write_text(json.dumps({"rule": J_, "groups": S, "takes": G}, indent=1)); print(json.dumps({"rule": J_, "groups": S}, indent=1))

"""Probe: (a) determinism - re-running a song with the same seeds gives the same dit_score;
(b) sensitivity of the AAS score to the scoring-noise seed (upstream default 42).

Regenerates seed 101 and 102 of every (set, lang) group without saving audio and scores each with noise seeds
42, 0, 1, 2. Writes exp_output/ace_aas/logs/probe_noise_seed.json.
Usage: python probe_noise_seed.py --server 127.0.0.1:8199
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_generation as rg  # noqa: E402

OUT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="127.0.0.1:8199")
    a = ap.parse_args()
    tmp = OUT / "logs/probe_noise_seed"
    tmp.mkdir(parents=True, exist_ok=True)
    res = {}
    for lset in ("full", "umka"):
        for lang in ("en", "ru"):
            for seed in (101, 102):
                tag = f"{lset}_{lang}_s{seed}"
                orig = json.loads((OUT / "aas" / f"{tag}.json").read_text(encoding="utf-8"))
                row = {"original_dit_score_seed42": orig["dit_score"]}
                for ns in (42, 0, 1, 2):
                    wf = rg.workflow(lset, lang, seed)
                    del wf["8"]
                    wf["9"]["inputs"]["noise_seed"] = ns
                    wf["9"]["inputs"]["save_path"] = ""
                    hist, _ = rg.run_one(a.server, wf)
                    rep = json.loads(hist["outputs"]["9"]["text"][0])
                    row[f"noise_{ns}"] = {"dit_score": rep["dit_score"], "lm_score": rep["lm_score"],
                                          "line_coverage_mean": rep["line_coverage_mean"],
                                          "mean_peak": [round(l["mean_peak"], 4) for l in rep["lines"] if not l["is_tag"]]}
                res[tag] = row
                print(tag, row["original_dit_score_seed42"], [row[f"noise_{n}"]["dit_score"] for n in (42, 0, 1, 2)],
                      flush=True)
    (OUT / "logs/probe_noise_seed.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

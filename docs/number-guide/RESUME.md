# Resume here (written 2026-12-24, before a reboot)

## Where we are

- **Pilot chapter** `generator.md`: rewritten after three reviews, number checks pass. **Kirill has not read it yet.** Nothing else of the guide is written before that.
- **Adversarial review** of the rewritten chapter was running at the reboot. Its notes: `.superpowers/sdd/2026-12-24-number-guide/adversarial-progress.md`, probes beside it. First point it raised: the random
  heads we switched off as a control add much less to the song than the seven reading heads do, so the control may be too weak. A fairer control switches off heads that add as much.
- **Earlier reviews:** `exp_output/number_guide/reviews/`.
- **Parameter book** `parameters.md`: built, 136 settings. **Findings** `findings.md`, **claims** `claims.md`.
- **Covers are repeatable** (`run_cover.py --jitter off`, the default).

## Next steps, in order

1. Finish the adversarial review: read its notes; if there is no final report, start a fresh reviewer from the notes. Run the fairer control with `cover_lab.py` (`off:L.H,...` takes any heads).
2. Fix the chapter once, run `check_generator.py`, tell Kirill it is ready to read.
3. If Kirill says yes: three experiments on the Russian jazz, eight seeds each: Heun sampler, extra steps after the same start, chunk mask 2. **Asked twice, not answered.** `cover_lab.py` needs an arm for each.
4. CHiAKi as the sung voice in the playground, and the credits page.

## Waiting for Kirill's ear

- `exp_output/fundamentals_acceptance/listen_2026-12-24_heads_off/`: does the wordless version sound like singing?
- `exp_output/fundamentals_acceptance/listen_2026-12-24_chiaki_blues_english/`: does CHiAKi sound weak or cut short in the blues?
- Which CHiAKi: plain or softer?

## How to run

```bash
PY=/home/newub/w/ComfyUI/.venv/bin/python; N=exp_output/number_guide; J=exp_output/pipeline_runs/2026-12-23-jazz
# covers with something changed inside (half a minute for 40); OUT needs takes/ audio/ results/harness/ logs/
systemd-run --user --scope -q -p MemoryMax=20G $PY scripts/number_guide/cover_lab.py $J/takes/chiA_s OUT base read7=off:2.6,3.10,3.11,4.3,5.8,5.9,6.8
COVER_ARCH=$PWD/OUT python3 exp_output/fundamentals_acceptance/scripts/score.py '*_s*'          # several minutes
.venv-music/bin/python scripts/number_guide/lab_table.py OUT base read7
# the chapter's numbers
.venv-music/bin/python scripts/number_guide/figures_generator.py $N/chiA_s6 docs/number-guide/img $N/other/seeds/finals_5_7_8.pt
.venv-music/bin/python scripts/number_guide/check_generator.py $N/chiA_s6
# the parameter book after a code change
(cd $N/parameters && python3 build_inventory.py && python3 check_inventory.py) && python3 scripts/number_guide/build_parameter_book.py
```

No ComfyUI server is needed for any of this, and none was left running. Trace files (`*.pt`) and audio are on disk only, not in git.

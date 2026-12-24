# Resume here (2026-12-24)

## Where we are

- **Pilot chapter** `generator.md`: reviewed four times (maths, reader, sources, adversarial), number checks pass. **Ready for Kirill to read.** Nothing else of the guide is written before that.
- **Reviews:** `exp_output/number_guide/reviews/` (the adversarial one was stopped by a reboot; its notes are complete enough and all points are handled).
- **Parameter book** `parameters.md`, **findings** `findings.md`, **claims** `claims.md`.
- **Later:** one interactive music guide with an "under the hood" part for people with a CS or maths background, made from these chapters (`docs/music-backlog.md`).

## Next steps, in order

1. Kirill reads the pilot; change what does not work for them; then the other chapters by the plan.
2. If Kirill says yes: three experiments on the Russian jazz, eight seeds each: Heun sampler, extra steps after the same start, chunk mask 2. `cover_lab.py` needs an arm for each.
3. Lost-word alarm: compare a word with itself across takes.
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

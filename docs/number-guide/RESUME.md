# Resume here (2026-12-24)

## Where we are

- **All chapters are written** (Kirill, 2026-12-24: "Let's write the rest of the chapters and then review"): `README.md` is the front page, then score, singer, mix, latent, codes, words, generator, judges, learning. Number checks pass.
- **Reviews are done**: newcomer, two maths reviews, sources, then a hostile one; reports and `triage.md` in `exp_output/number_guide/reviews/path/`. All accepted points are in the text. **The guide is ready for Kirill to read**, starting at `README.md`.
- **One ranked idea list:** `README.md`, *Ideas, ranked*.
- **Found while writing:** ComfyUI rounds the codes differently from ACE's authors (`docs/research/2026-12-24-comfyui-code-rounding.md`); our melody score had random noise and ComfyUI cut 18 ms off the start of our jazz guides (both fixed for new work); most lost words are the same in every take.

## Next steps, in order

1. Kirill reads; change what does not work for them.
2. Done: measures, line rule, guide length (`docs/research/2026-12-24-measure-repair.md`).
3. Done: new words and a take ranking (`docs/research/2026-12-24-rewrite-lost-words.md`). English adopted (Kirill hears "Umka"; voice "a bit synthetic", more than the Russian, not critical). Blues adopted by the rule, waiting for the ear. Left: «а динозавр орёт».
4. Then DCW, repaint. Word push only if low attention predicts lost words.
5. CHiAKi as the sung voice in the playground, and the credits page. Then the one interactive guide with the "under the hood" part.

## Waiting for Kirill's ear

- `exp_output/fundamentals_acceptance/listen_2026-12-24_new_words/`: the blues with new words (the English is heard).
- `exp_output/fundamentals_acceptance/listen_2026-12-24_rounding/`: three pairs, two ways to round the codes. Start with the blues.
- `exp_output/fundamentals_acceptance/listen_2026-12-24_heads_off/`: does the wordless version sound like singing?
- `exp_output/fundamentals_acceptance/listen_2026-12-24_chiaki_blues_english/`: does CHiAKi sound weak or cut short in the blues?

## How to run

PDFs for the phone: `uv run --no-project --with beautifulsoup4 --with lxml python scripts/number_guide/build_pdf.py` writes `docs/number-guide/pdf/` (not in git).

```bash
PY=/home/newub/w/ComfyUI/.venv/bin/python; N=exp_output/number_guide; J=exp_output/pipeline_runs/2026-12-23-jazz
# covers with something changed inside (half a minute for 40); OUT needs takes/ audio/ results/harness/ logs/
systemd-run --user --scope -q -p MemoryMax=20G $PY scripts/number_guide/cover_lab.py $J/takes/chiA_s OUT base read7=off:2.6,3.10,3.11,4.3,5.8,5.9,6.8
COVER_ARCH=$PWD/OUT python3 exp_output/fundamentals_acceptance/scripts/score.py '*_s*'          # several minutes
.venv-music/bin/python scripts/number_guide/lab_table.py OUT base read7
# the chapter's numbers
.venv-music/bin/python scripts/number_guide/figures_generator.py $N/chiA_s6 docs/number-guide/img $N/other/seeds/finals_5_7_8.pt
.venv-music/bin/python scripts/number_guide/check_generator.py $N/chiA_s6
# the other chapters: traces, pictures, number check, links (each trace script says how to run it at its top)
/home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/figures_path.py $N docs/number-guide/img
python3 scripts/number_guide/check_path.py && python3 scripts/number_guide/fix_links.py
# the parameter book after a code change
(cd $N/parameters && python3 build_inventory.py && python3 check_inventory.py) && python3 scripts/number_guide/build_parameter_book.py
```

No ComfyUI server is needed for any of this, and none was left running. Trace files (`*.pt`) and audio are on disk only, not in git.

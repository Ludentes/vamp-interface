# Timing every experiment

Kirill, 2026-12-25: "let's make sure we time all our experiments." The numbers feed the interactive orchestra (`docs/research/2026-12-25-interactive-orchestra.md`).

Run every step of an experiment through the timer:

```bash
python3 scripts/timed.py --log RUN/logs/timings.jsonl --step voice_korob --audio-seconds 38.4 -- COMMAND ...
```

It passes the output and the exit code through and adds one line: seconds, exit code, processor, graphics card, peak card memory, and how many times faster than playing it was.

- One step per line: score, voice, guide, takes, checks. Not one line for a whole run.
- **First and later runs are different numbers.** Loading the model is most of the first one. Say which it is, or put it in `--note`.
- On another machine run the same script there, so the card's name is recorded.
- Card memory is for the whole card: other programs count too.
- For live use the total is not enough. Also measure **from the change to the first sound that carries it**; `timed.py` cannot see that.
- Quote medians with the number of runs, and the slowest one: live music fails on the slowest, not on the median.

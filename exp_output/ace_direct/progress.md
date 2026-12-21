# ace_direct progress log

- 2026-12-21: started. Read the ACE docs, backlog entries, ComfyUI ace_step15.py / model_base / text_encoders/ace15.py, our
  ace_cover_control node, upstream ACE-Step-1.5 @ 2e59c9d (local clone under docs/research/sources/2026-12-20-music-pipeline-arch/repos/).
  Conditioning path mapped (see report.md). Key upstream find: user-supplied audio codes are a supported input
  (`convert_src_audio_to_codes`, `_decode_audio_codes_to_latents`), and with codes the noised start renoises the
  detokenized code latents, not a VAE latent.
- Probe stage 1 done: 28 clips cut (scripts/prep_clips.py, manifest results/clips.json). Stage 2 CPU encode works but is
  slow under load (ru_orig 69 s clip: 259 s, 10 GB RSS; the machine is shared). Remaining clips are cropped to the first
  40 s (ACE_DIRECT_CROP_S=40): the tokenizer pools each 5-frame window on its own, so codes are local and a crop changes
  nothing inside it. First result: VAE posterior std is 0.0003, so sampled vs mean latents give the same code 99.7 %.
- Partial probe (RU clips so far, results/codes_probe.md): exact codes almost never repeat across different audio (sung
  frames 0-2 %, even two ACE seeds of one cover 4 %), but the FSQ digits split: digits 0 and 2 (8 levels each) carry
  pitch (NMI with the sung MIDI 0.30 / 0.22; the others 0.03-0.05; MIDI decoded leave-one-clip-out 48 % from digits 0+2
  alone vs 19 % from the other four, majority 22 %). +3 semitones drops digit-0 agreement to 0.03 (5 s-shift baseline
  0.25); ACE's own K=0 takes keep it at 0.53-0.62 while digits 1,3,4,5 fall to 0.16-0.22 (below baseline). A decoder
  trained only on Awata/sine/flute guides reads our score from ACE-voiced takes at 51-55 % exact. So pitch is coded
  voice-independently; the other digits are voice/texture/phonetic content.
- Hint check: the detokenized hints are not a reconstruction of the VAE latent (cos 0.23-0.26 with the clip's own
  latent, R^2 < 0, norms 10.4 vs 7.9). Upstream's "noised start from codes" therefore starts from an off-distribution
  latent; a VAE decode of hints would not be a meaningful audition, so it was skipped.
- Scale probe (scripts/make_scale.py, analyse_scale.py, results/scale_probe.md): chromatic A2..A5, sine / saw / vowel-like
  tones. Digit 0 is a near-binary cyclic pitch code with a 6-semitone period (high for C, C#, D and F#, G, G#; low for
  D#, E, F and A, Bb, B), the same for saw and vowel (agreement 0.89, sine 0.59-0.60). Digits 0+2 give only 8-17
  distinct values over 37 notes; identical (d0,d2) pairs cluster at intervals 6, 12, 18, 24 (and 1, 5, 7). Full 6-digit
  codes separate most notes, but for the vowel tone identical full codes recur at 12 and 24 semitones. This matches the
  K=0 errors recorded in ace_ru_cover/report.md: Bb3 -> E4 (+6), C4 -> F#4 (+6), D4 -> G4 (+5), A3 -> A4 and G3 -> G4 (+12).
- Full probe done (31 clips + 3 scales). Doc, report, topic entry, changelog written. Note: the backlog edit
  ("Remove the middle man") was swept into another session's commit 5a11afa before this commit; content is mine.

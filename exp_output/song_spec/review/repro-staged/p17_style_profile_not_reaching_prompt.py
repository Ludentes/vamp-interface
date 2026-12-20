"""Probe: Style profile values reach the checks but not the LLM brief or the messages. A profile with other
limits still gets the common-practice numbers in its stage brief (the handbook's Stage sections are shared),
and violation texts hard-code 'larger than an octave' / 'a sixth' / 'octave and a third'. Also lists rules
that are not in the profile at all (hard-coded in staged.py)."""
import dataclasses
from _common import staged, lyric, good
from scripts.music_spec import staged_run

loose = dataclasses.replace(staged.COMMON_PRACTICE, name="probe_loose", max_leap=7, skeleton_max_leap=4,
                            skeleton_step_share=0.5, stress_on_beat=0.5, max_short_share=0.5)
staged.STYLES[loose.name] = loose
try:
    L = staged.facts(lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"))
    a = good()
    a["style"] = loose.name
    for stage in ("skeleton", "rhythm", "surface"):
        text = staged_run.prompt(stage, L, {k: v for k, v in a.items() if k in ("style", "plan", "harmony")},
                                 "en", "", None)
        nums = [s for s in ("75 %", "80 %", "20 %", "a sixth", "octave and a third", "over an octave") if s in text]
        print(f"{stage} brief for {loose.name} still states: {nums}")
    a["skeleton"]["lines"][1]["notes"] = "E4 F4 | B3 C4"   # 6-semitone leap > skeleton_max_leap=4
    print("skeleton message:", [x for x in staged.validate_skeleton(L, a) if "leap" in x])
    a["surface"]["lines"][1]["pitches"] = "C4 F4 E4 G3 C4"   # 9-semitone leap > max_leap=7
    print("surface message:", [x for x in staged.validate_surface(L, a) if "leap larger" in x])
finally:
    del staged.STYLES[loose.name]
print("Hard-coded, not in Style: skeleton 'step or third' <= 4 st; non-chord tone step <= 2 st; gap-fill "
      "return <= 4 st; last syllable hold 3 eighths with <= 2 of breath; skeleton window bar/4; 25 % missing "
      "skeleton; bpm 50-140; 1-4 bars per line; first chord role 'T'; degree() major/minor tables; leading "
      "tone = tonic+11; seventh rule only for quality '7'; similar_lines thresholds; chord vocabulary.")

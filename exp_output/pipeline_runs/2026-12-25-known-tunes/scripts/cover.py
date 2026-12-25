"""run_cover.py with the scan's genre captions added (same dry vocal wording as the recipe, genre words only, no artist names)."""
import os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(REPO / "exp_output/fundamentals_acceptance/scripts"))
import run_cover as RC  # noqa: E402
D = RC.C.DRY
RC.C.CAPTIONS.update({
 "pop": f"modern pop song, synth pads, electric bass, pop drums, catchy chorus, {D}, {{bpm}} bpm",
 "disco": f"1970s disco, four on the floor drums, octave bass line, funky rhythm guitar, string section, {D}, {{bpm}} bpm",
 "bossa": f"bossa nova, nylon-string guitar, soft syncopated chords, light shaker and rim click, upright bass, {D}, {{bpm}} bpm",
 "funk": f"funk, slap bass, wah-wah rhythm guitar, clavinet, tight syncopated drums, horn stabs, {D}, {{bpm}} bpm",
 "reggae": f"roots reggae, offbeat guitar skank, deep bass line, one drop drums, organ bubble, {D}, {{bpm}} bpm",
 "rock": f"rock song, distorted electric guitars, power chords, driving bass, loud acoustic drum kit, {D}, {{bpm}} bpm"})
if __name__ == "__main__": RC.main()

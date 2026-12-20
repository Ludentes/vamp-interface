# Shows: leap_recovery ignores 5-semitone leaps (design: "above 4"); development takes each phrase's best match, not the mean over pairs.
import sys; sys.path.insert(0, ".")
from scripts.music_spec.spec import Spec, Note
from scripts.music_spec.score_spec import melody_scores
def mk(pitches_per_line):
    notes, t = [], 0.0
    for li, ps in enumerate(pitches_per_line):
        for p in ps:
            notes.append(Note(t, p, 1.0, "la", li)); t += 1
        t += 1
    return Spec("x", 60, "C", [(i * 4.0, 4.0, (4, 4)) for i in range(int(t // 4) + 2)], notes, [])
# a perfect-fourth leap up (60->65) followed by another step up: unrecovered leap
s = mk([[60, 65, 67, 69]])
print("4th leap not recovered -> leap_recovery", melody_scores(s)["leap_recovery"], "(design: leap >4 st counts -> 0.0)")
# development: three phrases A, A' (similar contour), B (unrelated contour). Code: per-phrase max; design: mean over pairs.
s = mk([[60, 62, 64, 62], [62, 64, 66, 64], [70, 65, 60, 55]])
print("development code", round(melody_scores(s)["development"], 3))
from scripts.music_spec.score_spec import _contour, edit_sim
ph = [[n for n in s.notes if n.line == i] for i in range(3)]
pairs = [(0, 1), (0, 2), (1, 2)]
print("development design (mean over pairs)", round(sum(edit_sim(_contour(ph[a]), _contour(ph[b])) for a, b in pairs) / 3, 3))

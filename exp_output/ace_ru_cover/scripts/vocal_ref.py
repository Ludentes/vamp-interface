"""Write the harness's cached separated vocal (audio-separator, exp_output/music_eval/cache/sep) of a file as a
48 kHz WAV, for use as a cover timbre reference. Usage (harness env): python vocal_ref.py IN.flac OUT.wav"""
import sys
import soundfile as sf
sys.path.insert(0, "/home/newub/w/vamp-interface")
from scripts.music_eval.audio import SR, separate
v, _ = separate(sys.argv[1])
sf.write(sys.argv[2], v, SR)
print(sys.argv[2], len(v) / SR, "s at", SR)

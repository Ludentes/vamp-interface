"""Scratch wrapper: run_cover.py with one extra caption (arm A4). Same workflow, same settings; COVER_ARCH as env."""
import sys
sys.path.insert(0, "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/scripts")
sys.path.insert(0, "/home/newub/w/vamp-interface/exp_output/final_v3/scripts")
import ace_common as C
C.CAPTIONS["neutral_dry"] = "dry close-mic female vocal, piano, minimal reverb, intimate, {bpm} bpm"
import run_cover
run_cover.main()

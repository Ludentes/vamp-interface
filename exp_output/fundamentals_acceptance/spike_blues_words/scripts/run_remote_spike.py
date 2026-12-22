"""spike_blues_words: run_cover_remote.py (shard) with the extra neutral_dry caption of the jazz spike's wrapper. Same workflow and
settings otherwise. COVER_ARCH / COVER_AUDIO as env (set by run_arm.sh). Usage as run_cover_remote.py."""
import sys
sys.path.insert(0, "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/scripts")
sys.path.insert(0, "/home/newub/w/vamp-interface/exp_output/final_v3/scripts")
import ace_common as C
C.CAPTIONS["neutral_dry"] = "dry close-mic female vocal, piano, minimal reverb, intimate, {bpm} bpm"
import run_cover_remote
if __name__ == "__main__":
    run_cover_remote.RC.main()

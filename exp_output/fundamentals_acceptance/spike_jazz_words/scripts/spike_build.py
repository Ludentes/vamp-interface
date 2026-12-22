"""Scratch wrapper (spike_jazz_words, NOT a change to scripts/): run scripts.music_symbolic.build with the feel forced
straight (no swing, no laid-back vocal) for every part. Only the style's feel is overridden; everything else is the
committed build. Usage: python spike_build.py <build.py args>   (run from the repo root)"""
import runpy, sys
from scripts.music_symbolic import feel
feel.feel_for = lambda style: feel.Feel("straight")
sys.argv = ["scripts.music_symbolic.build"] + sys.argv[1:]
runpy.run_module("scripts.music_symbolic.build", run_name="__main__")

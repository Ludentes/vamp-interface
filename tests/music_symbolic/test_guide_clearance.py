"""Guide clearance: the band is carved under the voice per time-frequency cell, and a gate measures voice minus band on
sung 200 ms windows at 300-3400 Hz and 3-8 kHz (docs/research/2026-12-22-ace-cover-input-math.md, *Preventing overlaps
in future guides*). The jazz guide's noise kit sat 16 dB over the voice at 3-8 kHz and ACE dropped the words."""
import numpy as np

from scripts.music_symbolic import guide as G

SR = G.SR


def _vowel_line(seconds=4.0, on=0.5, off=3.5):
    """A sung 'vowel' (harmonic stack at 220 Hz with energy up to ~8 kHz, like a voice with consonant hiss) between
    on and off, silence elsewhere."""
    t = np.arange(int(seconds * SR)) / SR
    v = sum((1.0 / k) * np.sin(2 * np.pi * 220 * k * t) for k in range(1, 36))
    rng = np.random.default_rng(1)
    v = v + 0.05 * rng.standard_normal(len(t))
    env = ((t >= on) & (t < off)).astype(float)
    return 0.3 * v / np.max(np.abs(v)) * env


def _noise_kit(seconds=4.0, level=0.5):
    """A bright noise kit (ride/brush-like): white noise high-passed by a first difference, constant all song."""
    rng = np.random.default_rng(2)
    n = np.diff(rng.standard_normal(int(seconds * SR) + 1))
    return level * n / np.max(np.abs(n))


def test_uncarved_noise_kit_fails_the_gate():
    v, b = _vowel_line(), _noise_kit()
    rep = G.clearance(v, b)
    assert not rep["pass"]
    assert rep["bands"]["3-8kHz"]["median_db"] < 0


def test_carved_noise_kit_passes_the_gate():
    v, b = _vowel_line(), _noise_kit()
    rep = G.clearance(v, G.carve(v, b))
    assert rep["pass"], rep
    assert rep["bands"]["3-8kHz"]["share_under"] <= G.GATE_MAX_SHARE
    assert rep["bands"]["300-3400Hz"]["share_under"] <= G.GATE_MAX_SHARE


def test_carving_leaves_the_band_alone_where_the_voice_is_silent():
    v, b = _vowel_line(on=1.5, off=2.5), _noise_kit()
    c = G.carve(v, b)
    gap = slice(0, int(1.0 * SR))          # well before the voice (beyond the smoothing reach)
    tail = slice(int(3.0 * SR), int(3.9 * SR))
    for s in (gap, tail):
        assert np.sqrt(np.mean(c[s] ** 2)) > 0.9 * np.sqrt(np.mean(b[s] ** 2))


def test_carving_cuts_the_band_under_the_voice_inside_its_lanes():
    v, b = _vowel_line(), _noise_kit()
    c = G.carve(v, b)
    sung = slice(int(1.0 * SR), int(3.0 * SR))
    lo, hi = G.CARVE_RANGE_HZ
    lane = lambda x: G._band_pass(x, lo, hi)[sung]  # noqa: E731
    assert np.sqrt(np.mean(lane(c) ** 2)) < 0.5 * np.sqrt(np.mean(lane(b) ** 2))
    above = lambda x: G._band_pass(x, 10000.0, 20000.0)[sung]  # noqa: E731  cymbal air is left
    assert np.sqrt(np.mean(above(c) ** 2)) > 0.9 * np.sqrt(np.mean(above(b) ** 2))


def test_quiet_band_is_unchanged_and_passes():
    v = _vowel_line()
    b = _noise_kit(level=0.001)
    c = G.carve(v, b)
    assert np.allclose(c, b, atol=1e-4)
    assert G.clearance(v, c)["pass"]


def test_no_voice_means_no_sung_windows_and_no_verdict_failure():
    b = _noise_kit()
    rep = G.clearance(np.zeros_like(b), b)
    assert rep["sung_windows"] == 0 and rep["pass"]


def test_bass_under_the_voice_is_kept():
    """Carving is limited to the voice's lanes: a 60 Hz bass under the singing keeps its level (the groove)."""
    v = _vowel_line()
    t = np.arange(len(v)) / SR
    bass = 0.5 * np.sin(2 * np.pi * 60 * t)
    c = G.carve(v, bass)
    sung = slice(int(1.0 * SR), int(3.0 * SR))
    assert np.sqrt(np.mean(c[sung] ** 2)) > 0.9 * np.sqrt(np.mean(bass[sung] ** 2))

"""Gain arithmetic of the mix stage (kept separate so it is tested without audio)."""


def db_to_gain(db: float) -> float:
    return 10 ** (db / 20)


def balance_gain_db(vocal_lufs: float, piano_lufs: float, vocal_over_piano_lu: float) -> float:
    """Gain for the piano so that the vocal sits `vocal_over_piano_lu` LU above it (loudness measured over the
    sung region). Loudness scales 1:1 with gain in dB, so the answer is a difference."""
    return vocal_lufs - piano_lufs - vocal_over_piano_lu

"""The composer-fundamentals design probes were measured on music21 10.5.2; a different version may move readings."""


def test_music21_version_pinned():
    import music21
    assert music21.VERSION_STR == "10.5.2", (
        "design probes were measured on music21 10.5.2; run: uv pip install --python "
        "/home/newub/w/vamp-interface/.venv-music/bin/python music21==10.5.2")

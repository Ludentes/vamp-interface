import hashlib
import json

from playground.pipeline.run_record import parse_step, write_run


def test_run_record_lists_checksums_and_missing_files(tmp_path):
    steps = tmp_path / "steps"
    steps.mkdir()
    (steps / "02-chords.md").write_text(
        "# Chords\n\n## Chosen\nii-V-I\n\n## Chosen (ru)\nii-V-I по-русски\n\n## Why\nIt pulls home.\n\n"
        "## Alternatives\n- IV — no pull\n- I — already home\n")
    (steps / "01-idea.md").write_text("# Idea\n\n## Chosen\nA museum at night.\n\n## Why\nQuiet.\n")
    audio = tmp_path / "chords.m4a"
    audio.write_bytes(b"abc")
    meta = {"title": "T", "language": "ru", "style": "jazz_standard", "key": "Eb", "bpm": 120, "metre": "4/4",
            "commit": "abc123"}
    run = json.loads(write_run(tmp_path / "run", meta, steps,
                               {"chords": [audio, tmp_path / "gone.m4a"], "mix": [tmp_path / "no.flac"]}).read_text())
    assert run["song"]["bpm"] == 120 and "commit" not in run["song"]
    assert [s["id"] for s in run["steps"]] == ["idea", "chords", "mix"]   # a step with files only is not dropped
    idea, chords, mix = run["steps"]
    assert idea["chosen"] == {"en": "A museum at night.", "ru": "A museum at night."}
    assert chords["title"] == {"en": "Chords", "ru": "Chords"}
    assert chords["chosen"] == {"en": "ii-V-I", "ru": "ii-V-I по-русски"}
    assert chords["why"]["en"] == "It pulls home."
    assert chords["alternatives"][1] == {"what": {"en": "I", "ru": "I"},
                                         "effect": {"en": "already home", "ru": "already home"}}
    assert chords["commit"] == "abc123"
    assert chords["artefacts"][0] == {"path": str(audio), "kind": "audio", "sha256": hashlib.sha256(b"abc").hexdigest()}
    assert chords["artefacts"][1] == {"path": str(tmp_path / "gone.m4a"), "kind": "audio", "sha256": None,
                                      "missing": True}
    assert mix["artefacts"][0]["missing"] is True


def test_steps_may_come_from_several_folders(tmp_path):
    for folder, n in (("writer", 2), ("mine", 7), ("mine", 1)):
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / f"{n}_s{n}.md").write_text(f"# S\n\n## Chosen (ru)\nx\n\n## Why\ny\n")
    run = json.loads(write_run(tmp_path / "r", {}, [tmp_path / "writer", tmp_path / "mine"], {}).read_text())
    assert [s["id"] for s in run["steps"]] == ["s1", "s2", "s7"]


def test_hard_wrapped_lines_are_one_paragraph():
    step = parse_step("# S\n\n## Chosen\nOne long\nsentence.\n\nSecond paragraph\nwraps.\n\n## Why\n- a\n- b\n")
    assert step["chosen"]["en"] == "One long sentence.\n\nSecond paragraph wraps."
    assert step["why"]["en"] == "- a\n- b"

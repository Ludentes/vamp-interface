import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "check_docs", Path(__file__).parents[2] / "scripts/research/check_docs.py")
check_docs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_docs)

GOOD = "---\nstatus: live\ntopic: music\n---\n\n# Title\n"


def make(tmp_path, name="2026-12-25-a.md", text=GOOD, index="see `2026-12-25-a.md`"):
    root = tmp_path / "research"
    (root / "_topics").mkdir(parents=True)
    (root / "_topics/music.md").write_text(index)
    (root / name).write_text(text)
    return root


def problems(root):
    return [p for _, p in check_docs.check(root, since="2026-12-01")]


def test_good_document_has_no_problems(tmp_path):
    assert problems(make(tmp_path)) == []


def test_missing_frontmatter(tmp_path):
    assert problems(make(tmp_path, text="# Title\n")) == ["no frontmatter"]


def test_unknown_status_and_topic(tmp_path):
    text = GOOD.replace("live", "done").replace("music", "cooking")
    assert problems(make(tmp_path, text=text)) == [
        "status is 'done'", "topic 'cooking' has no index"]


def test_superseded_needs_a_successor(tmp_path):
    assert problems(make(tmp_path, text=GOOD.replace("live", "superseded"))) == [
        "superseded without superseded_by"]


def test_not_listed(tmp_path):
    assert problems(make(tmp_path, index="nothing")) == ["not listed in any topic index"]


def test_longer_name_in_index_does_not_count(tmp_path):
    assert problems(make(tmp_path, index="`2026-12-25-a-second.md`")) == ["not listed in any topic index"]


def test_numbered_heading_outside_code_only(tmp_path):
    assert problems(make(tmp_path, text=GOOD + "\n## 2. Method\n")) == ["numbered heading: ## 2. Method"]
    (tmp_path / "x").mkdir()
    assert problems(make(tmp_path / "x", text=GOOD + "\n```\n## 2. Method\n```\n")) == []


def test_older_documents_are_left_alone(tmp_path):
    assert problems(make(tmp_path, name="2026-05-01-old.md", text="# Title\n")) == []


def test_source_folder_needs_a_log(tmp_path):
    root = make(tmp_path)
    (root / "sources/2026-12-25-x").mkdir(parents=True)
    assert problems(root) == ["source folder without fetch-log.jsonl"]

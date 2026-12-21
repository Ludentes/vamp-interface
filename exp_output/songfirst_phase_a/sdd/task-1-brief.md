### Task 1: Repository scaffold

**Files:**
- Create in `/home/newub/w/songfirst/`: `pyproject.toml`, `LICENSE` (Apache-2.0 text), `.gitignore`, `README.md`,
  `GUIDE.md`, `THIRD_PARTY.md`, `docs/{concepts,styles,troubleshooting,hardware,decisions}.md` (headings and one-line
  intents only), `src/songfirst/__init__.py` (`__version__ = "0.1.0"`), `.github/workflows/tests.yml`,
  `tests/test_package.py`

**Interfaces:**
- Produces: the importable package `songfirst`; `uv run pytest` works; CI runs on push.

- [ ] **Step 1: Write the failing test** `tests/test_package.py::test_version`: `import songfirst; assert songfirst.__version__ == "0.1.0"`.
- [ ] **Step 2: Run it.** `uv run pytest -q`, expected FAIL (no package yet).
- [ ] **Step 3: Create the files.**
  - `pyproject.toml`: src layout, `requires-python = ">=3.12,<3.13"`, a `songfirst = "songfirst.cli:main"` script
    entry, and a pytest dev group.
  - `.gitignore`: the audio list from Global Constraints, plus `.venv/`, `songs/`, `__pycache__/`.
  - CI: `ubuntu-latest`, `astral-sh/setup-uv`, `uv sync`, `uv run pytest -q`.
- [ ] **Step 4: Run it.** `uv run pytest -q`, expected PASS.
- [ ] **Step 5: Create the private GitHub repo and push.** This needs Kirill's go-ahead: it is the first outward
  action. `gh repo create songfirst --private --source . --push`. CI goes green on GitHub.


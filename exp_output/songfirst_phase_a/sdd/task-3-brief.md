### Task 3: LLM client

**Files:**
- Create: `src/songfirst/llm.py`, `tests/test_llm.py`

**Interfaces:**
- Produces: `ask(prompt: str, *, stage: str, log: Path | None = None) -> str` and `LLMError(Exception)`.
  - It reads `SONGFIRST_LLM_BASE_URL`, `SONGFIRST_LLM_API_KEY` and `SONGFIRST_LLM_MODEL`. A missing variable raises
    `LLMError` naming the variable.
  - It POSTs `{base}/chat/completions` with one user message and `temperature` from the optional
    `SONGFIRST_LLM_TEMPERATURE` (default 0.7).
  - It retries HTTP 429 and 5xx three times, waiting 2, 4 and 8 s (the waits are injectable for tests).
  - It appends the prompt and the answer to `log` as JSONL.
  - Standard library only (`urllib.request`).

- [ ] **Step 1: Write the failing tests** against a local `http.server` fake in a thread:
  - `test_returns_content`: a 200 response with `choices[0].message.content == "ok"` returns `"ok"`.
  - `test_retries_then_succeeds`: 429, 429, then 200 returns the answer after 3 calls.
  - `test_gives_up_with_stage`: four 500s raise `LLMError` containing `"harmony"` (the stage) and `"500"`.
  - `test_empty_choices`: a 200 with `{"choices": []}` raises `LLMError` containing `"no answer"`.
  - `test_missing_env`: no `SONGFIRST_LLM_MODEL` raises `LLMError` containing that name.
  - `test_logs_jsonl`: one line per call, with keys `stage`, `prompt` and `answer`.
- [ ] **Step 2: Run them.** Expected FAIL.
- [ ] **Step 3: Implement `ask`.**
- [ ] **Step 4: Run them.** Expected PASS.
- [ ] **Step 5: Commit and push.**


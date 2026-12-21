# Task 3 report: LLM client
- Wrote tests/test_llm.py (10 tests, local http.server fake on 127.0.0.1 ephemeral port, shut down in fixture), then src/songfirst/llm.py.
- RED: collection error (no songfirst.llm). GREEN: full suite 33 passed.
- Extras beyond brief: trailing-slash base, temperature env, 4xx not retried, connection error retried, key never in errors/log.
- `sleep` keyword injectable; waits [2,4,8] asserted. 4xx other than 429 raises at once.
- Concern: constraints.md says trailer "Claude Opus 5.5"; I used my own model line (Claude Sonnet 5.5) per the task. Request timeout is 300 s (fixed).

## Fix round
- Redirects refused via opener (3xx -> LLMError, one request only); ValueError caught on body decode; 4xx message carries first 300 chars of body with key replaced by ***; fake server returns last/500 when responses exhausted (supports raw bytes and extra headers).
- 4 new tests; llm tests 14 passed, full suite 37 passed.

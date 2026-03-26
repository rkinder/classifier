# TODO

- [x] Implement `SubjectApplicabilityScorer` in `main.py`
- [x] Add demo/CLI flow in `main.py`
- [x] Add documentation and usage examples in `README.md`
- [x] Run sanity check (`python3 main.py`)
- [x] Update TODO status
- [x] Add explainability API (`explain_score`) to `main.py`
- [x] Add CLI args for subject/file/explain mode
- [x] Document explain mode in `README.md`
- [x] Run explain-mode validation against sample markdown

## LLM Tuning Integration
- [x] Add optional `.env` loading and API key resolution for Blackbox/OpenAI-compatible client
- [x] Add LLM tuning helper with structured JSON contract + validation
- [x] Add safe parameter clamping/fallback behavior for tuner outputs
- [x] Add scorer method to apply LLM suggestions from feedback context
- [x] Add CLI flags for LLM-assisted tuning
- [x] Document `.env` and LLM tuning usage in `README.md`
- [x] Run thorough deterministic path tests
- [x] Run thorough LLM path tests (valid/malformed/missing-key/clamp/end-to-end)
- [x] Update TODO status after testing

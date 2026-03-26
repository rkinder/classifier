# classifier

A dependency-free Python relevance scorer that estimates how applicable an article is to a subject, returning a score in **[0.0, 1.0]**.

- `1.0` => very likely about the subject
- `0.0` => likely unrelated

It supports a feedback loop so you can correct mistakes and improve future scores.

## How it works (no initial LLM required)

`SubjectApplicabilityScorer` uses deterministic text features:

- token matches between article and subject profile
- phrase matches
- simple density/coverage features
- weighted linear score mapped to `[0,1]` via sigmoid

Feedback updates the weights online:

- positive feedback (`is_relevant=True`) increases weights for matched features
- negative feedback decreases those weights
- model state is saved to `scorer_state.json`

## Usage

```python
from main import SubjectApplicabilityScorer

scorer = SubjectApplicabilityScorer()

subject = "machine learning, neural networks"
article = "This article explains neural network optimization and model evaluation."

score = scorer.score(article, subject)
print(score)  # float in [0.0, 1.0]

# Feedback loop: if score was too low but article is relevant
updated = scorer.submit_feedback(article, subject, is_relevant=True)
print(updated)
```

## Run demo

```bash
python3 main.py
```

The demo prints:

- initial score
- score after positive feedback
- unrelated score
- unrelated score after negative feedback

## Explainability mode (why a score was assigned)

You can score a file directly and print feature-level contributions:

```bash
python3 main.py \
  --subject "cybersecurity" \
  --article-file ./samples/sample1.md.md \
  --explain
```

Optional feedback update in the same call:

```bash
python3 main.py \
  --subject "cybersecurity" \
  --article-file ./samples/sample1.md.md \
  --explain \
  --feedback relevant
```

Explanation output includes:

- `bias`: base offset
- `meta_feature`: coverage/density term
- top token contributions (`weight * feature_value`)
- top phrase contributions (`weight * feature_value`)
- `raw_score` and final sigmoid `score`

## Optional LLM-assisted tuning from feedback (Blackbox/OpenAI-compatible)

The scorer now supports an optional LLM advisor that suggests **bounded** tuning updates
before applying normal feedback learning.

### 1) Put your API key in `.env`

Create a local `.env` file in the project root:

```bash
BLACKBOX_API_KEY=your_api_key_here
```

You can also use a different environment variable name via CLI.

### 2) Run with LLM tuning enabled

```bash
python3 main.py \
  --subject "cybersecurity" \
  --article-file ./samples/sample1.md \
  --feedback relevant \
  --tune-with-llm
```

Optional provider/model args:

```bash
python3 main.py \
  --subject "cybersecurity" \
  --article-file ./samples/sample1.md \
  --feedback relevant \
  --tune-with-llm \
  --llm-model "gpt-4o-mini" \
  --llm-base-url "https://api.openai.com/v1" \
  --llm-api-key-env "BLACKBOX_API_KEY" \
  --dotenv-path ".env"
```

Environment-variable defaults (used when corresponding CLI args are omitted):

- `BLACKBOX_API_KEY` (or your custom `--llm-api-key-env`)
- `BLACKBOX_MODEL` (default model)
- `BLACKBOX_BASE_URL` (default base URL)
- `BLACKBOX_TIMEOUT_SECONDS` (HTTP timeout)
- `SCORER_MODEL_PATH` (default state file path)
- `SCORER_LEARNING_RATE` (default scorer learning rate)

### Safety behavior

The LLM suggestion is treated as advisory and is constrained with guardrails:

- learning rate clamped to `[0.01, 1.0]`
- bias delta clamped to `[-0.5, 0.5]`
- token/phrase deltas clamped to `[-1.0, 1.0]`
- weight bounds remain enforced after update
- malformed/unavailable LLM responses gracefully fall back to no-op suggestions

## Notes

- Core scoring stays deterministic and dependency-free.
- LLM usage is optional and only used when `--tune-with-llm` is explicitly passed.

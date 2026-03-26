# Classifier — Design Notes

## What This Is

A dependency-free article relevance scorer built around a logistic regression model with online learning. It scores articles `[0.0, 1.0]` against a subject using learned token/phrase weights passed through a sigmoid. State persists to `scorer_state.json`. No external ML libraries required.

The LLM tuning layer (`--tune-with-llm`) consults an OpenAI-compatible API (Blackbox by default) to suggest bounded weight adjustments before each gradient update. The LLM reasons about *why* a score is wrong; the scorer applies the correction.

---

## Architecture

```
Article + Subject
      │
      ▼
SubjectApplicabilityScorer
  ├── score()               → [0.0, 1.0]
  ├── explain_score()       → per-token contribution breakdown
  ├── submit_feedback()     → online gradient update
  ├── evaluate()            → precision / recall / F1 over labeled set
  └── tune_from_feedback_with_llm()
            │
            ├── explain_score() context
            ├── evaluate() summary (optional, via --eval-set)
            └── LLMTuningAdvisor.suggest()
                      │
                      └── bounded weight deltas applied before gradient update
```

---

## Bugs Fixed

### 1. Double bias update
**Original code:**
```python
model.bias += self.learning_rate * error * 0.5
model.bias += self.learning_rate * error * meta_feature
```
The bias was updated twice per feedback call — once with a constant scale factor and once with `meta_feature`. With a near-maximum error this caused single-step saturation to 0.0 or 1.0.

**Fix:** Removed the `* 0.5` line. Bias updated once via `meta_feature` only.

### 2. Coverage inflated by negative-weight tokens
**Problem:** `meta_feature = 2.0 * coverage + density` counted *all* matched tokens toward coverage regardless of weight sign. Articles with many negative-weight tokens (stop words, URL fragments) still received a high coverage boost, causing false positives.

**Fix:** Coverage now counts only tokens with positive weights.

### 3. Gradient saturation on long articles
**Problem:** Feature values (`1 + log1p(tf)`) were raw counts — a token appearing 20 times in a long article produced a feature value ~4x larger than the same token appearing 5 times in a short article. Combined with learning rate and error, single-step weight deltas exceeded ±1.0 routinely.

**Fix:** Feature values normalized by `total_terms` (article length), making them relative frequencies rather than absolute log-counts.

### 4. `BLACKBOX_BASE_URL` commented out in `.env`
LLM calls were hitting `https://api.openai.com/v1` (the hardcoded default) instead of the Blackbox endpoint, causing silent auth failures and fallback to no-op tuning suggestions.

---

## Improvements Made

### Stop word filtering
Added `_STOP_WORDS` set covering common English stop words, URL components (`https`, `www`, `com`, `org`), and frontmatter metadata tokens (`jpg`, `png`, `source`, `published`, `created`, `content`, `title`, `author`, `tags`). Vocabulary expansion in `submit_feedback` filters these out before adding tokens to the model.

Without this, the top-20 most-frequent tokens from any article were dominated by stop words and URL fragments, crowding out meaningful domain terms like `vulnerability`, `exploit`, `malware`.

Vocabulary expansion pool also widened from top-20 to top-50 to ensure enough candidates survive the filter.

### Weight decay
A `0.005` decay factor applied to all weights on every feedback call. Early bad training examples no longer persist permanently — stale weights fade over ~140 feedback calls without requiring manual state resets.

### Evaluation harness
`evaluate()` method scores a labeled dataset and returns precision, recall, F1, and per-item false positive/negative details including top contributing tokens. This data is also passed into the LLM tuning context via `--eval-set`, so the LLM can reason about systematic failures across the dataset rather than reacting to one article at a time.

---

## The Cold Start Problem

An untrained model seeds vocabulary only from the literal subject name. `--subject "cybersecurity"` produces one token: `cybersecurity`. Any article that doesn't contain that exact word defaults to `sigmoid(-1.0) ≈ 0.269` — the same score for both a PolyShell exploit writeup and a dog food article.

**Workaround available now:** Pass a comma-delimited subject with related terms:
```
--subject "cybersecurity, malware, vulnerability, exploit, threat actor, data breach"
```
`_extract_subject_seed` parses these into initial token weights (single words at 1.0) and phrase weights (multi-word at 1.5) before any training.

**Better long-term fix:** A subject config file that maps subject names to seed vocabularies, making cold-start bootstrapping reproducible across environments.

---

## Intended Pipeline

This classifier is designed as one stage in a larger multi-agent pipeline:

```
Polling Agent (collection)
      │
      │  raw articles
      ▼
Classifier (relevance scoring)
      │
      │  enriched JSON
      ▼
Summarization LLM
      │
      │  summaries
      ▼
Consumer (dashboard / alerts / digest)
```

### The Enriched JSON Pattern

A key insight from development: the classifier's output belongs *in the document*, not just as a gate. The JSON envelope passed to the summarization LLM should carry both:

```json
{
  "metadata": {
    "source": "https://...",
    "collected_at": "2026-03-25T14:32:00Z",
    "subject": "cybersecurity"
  },
  "classification": {
    "score": 0.94,
    "relevant": true,
    "top_subject_signals": ["vulnerability", "exploit", "malware", "threat actor"],
    "top_article_signals": [
      {"token": "polyshell", "contribution": 0.84},
      {"token": "vulnerability", "contribution": 0.61},
      {"token": "remote code execution", "contribution": 0.58}
    ]
  },
  "content": "raw article text..."
}
```

The `classification` block becomes prompt scaffolding. The summarization LLM doesn't have to infer what matters — the classifier has already answered that. This is particularly valuable when the LLM is asked to surface **novel attack paths and previously unknown malware**, since the classifier's known-vocabulary signals anchor the LLM on established patterns while leaving it free to reason about terms it has never seen before.

### The Feedback Loop

The two systems compensate for each other's weaknesses:

| Classifier weakness | LLM strength |
|---|---|
| Can't recognize novel terms not yet in vocabulary | Understands novel terms from context |
| **LLM weakness** | **Classifier strength** |
| May hallucinate relevance without grounding | Provides verified, weight-grounded signal |

Every novel term the LLM identifies and a human marks as relevant flows back into the classifier via `submit_feedback`. `polyshell` was an unknown zero-weight token before one training pass. The classifier's vocabulary of known threats grows from the LLM's novelty detection. The two systems train each other — which was the goal from the start.

---

## What's Not Yet Built

| Feature | Notes |
|---|---|
| `get_summary_context()` method | Returns top global + local signals for a given article; intended as the interface point between classifier and polling agent. Needs the polling agent codebase to implement properly. |
| Phrase learning from articles | Currently only the subject name seeds phrases. High-value bigrams from article content (`remote code execution`, `data breach`) would improve precision. |
| LLM advisor memory across sessions | Each tuning call starts fresh with no history of prior adjustments, risking redundant or conflicting suggestions over multiple sessions. |
| Subject config file | Reproducible seed vocabularies per subject, removing cold-start dependency on comma-delimited CLI input. |
| Concurrency / file locking | `scorer_state.json` has no write lock. Multiple simultaneous `submit_feedback` callers will race. Needs a file lock or a queue in front of the writer if deployed as a service. |

---

## CLI Reference

```
# Score an article
python3 main.py --subject "cybersecurity" --article-file article.md

# Score with feature breakdown
python3 main.py --subject "cybersecurity" --article-file article.md --explain

# Submit feedback
python3 main.py --subject "cybersecurity" --article-file article.md --feedback relevant

# LLM-assisted tuning with eval context
python3 main.py --subject "cybersecurity" --article-file article.md \
  --tune-with-llm --feedback relevant --eval-set eval_set.json

# Run evaluation only
python3 main.py --evaluate eval_set.json

# Use a separate model state file
python3 main.py --subject "cybersecurity" --article-file article.md --model-path test_state.json
```

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `BLACKBOX_API_KEY` | — | API key for LLM tuning advisor (required for `--tune-with-llm`) |
| `BLACKBOX_BASE_URL` | `https://api.openai.com/v1` | Base URL for OpenAI-compatible API |
| `BLACKBOX_MODEL` | `gpt-4o-mini` | Model name for tuning advisor |
| `BLACKBOX_TIMEOUT_SECONDS` | `30` | Request timeout |
| `SCORER_MODEL_PATH` | `scorer_state.json` | Path to persisted model weights |
| `SCORER_LEARNING_RATE` | `0.3` | Learning rate for gradient updates |

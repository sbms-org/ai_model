# ai_model — provider review summarizer

From-scratch NLP service that turns a provider's published client reviews into a
short, grounded bullet summary. It deploys independently (Docker on Render.com)
and is called by `api/` as the preferred summarizer. The API keeps its existing
Cloudflare Workers AI implementation as a fallback.

No hosted LLM API is called. The pipeline is:

1. **Data cleaning + PII filtering** (`app/data.py`, `app/pii.py`)
2. **Deterministic tokenizer artifact** (`app/tokenizer.py`)
3. **Hybrid model** (`app/model.py`, `app/summarizer.py`)
   - deterministic rating-aware extractive summarizer (always available), and
   - a small from-scratch PyTorch GRU encoder-decoder with additive attention
     trained on weak-supervision targets from the extractive teacher.
4. **Grounded inference** — seq2seq output is used only when it passes length,
   PII and grounding checks; otherwise the extractive summary is returned.
5. **HTTP server** (`app/server.py`) with `GET /health` and `POST /summarize`.

## Repository layout

```
ai_model/
  app/
    config.py        # env/settings
    data.py          # dataset loading, cleaning, grouping, deterministic split
    pii.py           # PII detect/redact
    tokenizer.py     # vocabulary fit/save/load/encode/decode
    model.py         # PyTorch seq2seq (CPU-friendly, optional import)
    summarizer.py    # extractive teacher + seq2seq inference + validation
    schemas.py       # /summarize request validation
    metrics.py       # ROUGE-N/L, grounding, compression, percentile
    server.py        # stdlib ThreadingHTTPServer contract
  artifacts/         # tokenizer.json + config.json (seq2seq.pt produced by training)
  data/seed_reviews.jsonl
  train.py           # preprocessing + training CLI
  evaluate.py        # ROUGE/grounding/sentiment/length/latency gates
  tests/             # unittest suite (PII, data, tokenizer, metrics, summarizer, server)
  Dockerfile
  render.yaml
```

## HTTP contract

### `GET /health` (public)

Used by Render health checks and the API's cached health probe.

```json
{
  "status": "ok",
  "ready": true,
  "modelVersion": "sbrev-hybrid-v1",
  "backend": "seq2seq",
  "torchAvailable": true,
  "authConfigured": true,
  "uptimeSeconds": 12.345
}
```

`backend` is `seq2seq` when `artifacts/seq2seq.pt` loaded, otherwise
`hybrid-extractive`. Both report `ready: true`.

### `POST /summarize`

Auth: `Authorization: Bearer <AI_MODEL_API_KEY>` or `X-API-Key: <AI_MODEL_API_KEY>`.
If `AI_MODEL_API_KEY` is unset the service returns `503
AI_MODEL_AUTH_NOT_CONFIGURED` for `/summarize` (and `/health` reports
`authConfigured: false`). `/health` stays public for Render.

Request (JSON, max 512 KB):

```json
{
  "providerId": "provider-profile-uuid",
  "providerName": "Abebe Plumbing",
  "reviews": [
    {"id": "review-uuid", "rating": 5, "comment": "Very professional and tidy."},
    {"id": "review-uuid-2", "rating": 2, "comment": "The tap still drips."}
  ],
  "maxReviews": 40,
  "maxChars": 3000,
  "maxBullets": 4
}
```

- `reviews` is required, 1–200 items (API sends at most 40 by default).
- `rating` must be an integer 1–5; `comment` is string or `null` (max 5000 chars).
- `maxReviews` 1–100 (default 40), `maxChars` 200–6000 (default 3000),
  `maxBullets` 2–5 (default 4).

Success `200`:

```json
{
  "providerId": "provider-profile-uuid",
  "summary": "• Abebe arrived on time and fixed the leaking kitchen pipe in under an hour.\n• The bathroom tap still drips after the repair.",
  "modelVersion": "sbrev-hybrid-v1",
  "source": "ai_model",
  "reviewCount": 12,
  "bullets": 2,
  "grounded": true,
  "groundingScore": 1.0,
  "averageRating": 4.17,
  "positiveRatio": 0.6667,
  "backend": "seq2seq",
  "latencyMs": 18.4
}
```

Errors use `{ "error": { "code": "...", "message": "..." } }`:

| Status | Code | When |
|---|---|---|
| 400 | `INVALID_JSON` | body is not JSON |
| 401 | `UNAUTHORIZED` | missing/wrong API key |
| 404 | `NOT_FOUND` | unknown path |
| 405 | `METHOD_NOT_ALLOWED` | wrong method (with `Allow` header) |
| 413 | `PAYLOAD_TOO_LARGE` | body > 512 KB or combined text > 200k chars |
| 422 | `NO_REVIEWS` / `TOO_MANY_REVIEWS` / `VALIDATION_FAILED` | invalid payload |
| 503 | `AI_MODEL_AUTH_NOT_CONFIGURED` | server has no `AI_MODEL_API_KEY` |
| 500 | `INTERNAL_ERROR` | unexpected failure |

No browser CORS headers are emitted: the service is server-to-server only.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `AI_MODEL_API_KEY` | _(empty)_ | Shared secret required on `POST /summarize` |
| `AI_MODEL_VERSION` | `sbrev-hybrid-v1` | Version returned as `modelVersion` |
| `PORT` | `8000` | Listen port (Render injects this) |
| `HOST` | `0.0.0.0` | Bind address |

Client-side (in `api/`): `AI_MODEL_URL`, `AI_MODEL_API_KEY`,
`AI_MODEL_TIMEOUT_MS`, `AI_MODEL_HEALTH_TTL_MS`, `AI_MODEL_ENABLED`,
plus optional circuit-breaker tuning (`AI_MODEL_FAILURE_THRESHOLD`,
`AI_MODEL_COOLDOWN_MS`).

## Local development

Requires Python 3.10+. PyTorch is only needed for seq2seq training; the
extractive backend, evaluation and tests run on the standard library.

```bash
cd ai_model

# 1. Deterministic preprocessing artifacts (works without torch)
python3 train.py --preprocess-only

# 2. Run tests (PII, data, tokenizer, metrics, summarizer, HTTP contract)
python3 -m unittest discover -v

# 3. Evaluation gates (ROUGE-1/2/L, grounding, sentiment, compression, latency)
python3 evaluate.py

# 4. Run the service locally
AI_MODEL_API_KEY=dev-secret python3 -m app.server
curl -s localhost:8000/health
curl -s -X POST localhost:8000/summarize \
  -H 'Authorization: Bearer dev-secret' \
  -H 'Content-Type: application/json' \
  -d '{"providerName":"Demo","reviews":[{"rating":5,"comment":"Very professional and punctual."}]}'
```

Training a seq2seq checkpoint requires a Torch environment (Docker image or
`pip install --index-url https://download.pytorch.org/whl/cpu -r requirements.txt`):

```bash
python3 train.py --data data/seed_reviews.jsonl --out artifacts --epochs 12 --seed 13
python3 evaluate.py --data data/seed_reviews.jsonl --out artifacts
```

For real data, export published reviews (see `data/README.md`) to
`data/private/reviews.jsonl` and pass `--data data/private/reviews.jsonl`.
Cleaning drops PII rows before tokenization/training. Keep train/eval provider
splits disjoint (automatic via deterministic provider hash).

## Evaluation

`evaluate.py` reports and gates on:

- `rouge1`, `rouge2`, `rougeL` against the deterministic extractive reference
  on the held-out provider split (defaults: ≥ 0.30 / 0.10 / 0.25);
- `grounding` — fraction of content words/numbers in the summary that appear in
  the source reviews/metadata (default ≥ 0.90);
- `sentimentAccuracy` — polarity cues must not contradict the average rating;
- `compressionRatio` — summary words / comment words (default ≤ 0.75);
- latency p95 (default ≤ 2500 ms) and summary length ≤ 600 chars.

It writes `artifacts/eval_report.json` and exits non-zero when a gate fails.
The seed corpus is tiny; replace it with real data before drawing quality
conclusions.

## Docker

```bash
docker build -t servicebook-ai-model ./ai_model
docker run --rm -p 8000:8000 -e AI_MODEL_API_KEY=dev-secret servicebook-ai-model
```

The Dockerfile uses `python:3.11-slim`, installs CPU-only PyTorch, trains the
tiny deterministic seq2seq model at build time, evaluates as a smoke check,
and runs as a non-root user with a container `HEALTHCHECK`. The model loads in
well under a second on CPU.

## Render.com settings

Deploy `ai_model` **before** configuring the API to point at it.

1. Push the `ai_model` repository to GitHub (branch
   `feat/ai-model-review-summarizer` or merge after review).
2. In Render: **New → Web Service** → connect the repo.
3. Settings:
   - **Runtime:** Docker
   - **Root Directory:** repository root (or `ai_model` if the repo is a monorepo)
   - **Dockerfile Path:** `./Dockerfile`
   - **Health Check Path:** `/health`
   - **Instance Type:** Starter or higher is recommended. The Free instance
     spins down after inactivity; the API tolerates cold starts via a cached
     health check, strict inference timeout and Cloudflare fallback, but the
     first request after spin-down will fall back while the container wakes.
   - **Auto-Deploy:** on (or manual for controlled rollouts)
4. Environment variables:
   - `AI_MODEL_API_KEY` — generate a long random secret (for example
     `openssl rand -hex 32`). Copy the same value to the API's
     `AI_MODEL_API_KEY`.
   - `AI_MODEL_VERSION` — optional, defaults to `sbrev-hybrid-v1`; bump when
     retraining changes behavior so cached rows and clients can identify it.
   - Do not set `PORT`; Render injects it.
5. Deploy and verify:

```bash
curl -s https://<ai-model-service>.onrender.com/health
# {"status":"ok","ready":true,...,"authConfigured":true}
```

6. In the API service (Render), set:
   - `AI_MODEL_ENABLED=true`
   - `AI_MODEL_URL=https://<ai-model-service>.onrender.com` (no trailing `/summarize`)
   - `AI_MODEL_API_KEY=<same secret>`
   - `AI_MODEL_TIMEOUT_MS=12000` (tune below the API request timeout)
   - `AI_MODEL_HEALTH_TTL_MS=30000`
   - optional: `AI_MODEL_FAILURE_THRESHOLD=3`, `AI_MODEL_COOLDOWN_MS=60000`
   - keep the existing `CF_ACCOUNT_ID`, `CF_API_TOKEN`, `CF_AI_MODEL` values for
     fallback.
   Then run migration `0025` and redeploy `api/`.

`render.yaml` in this directory is an optional Blueprint equivalent. It marks
`AI_MODEL_API_KEY` as `sync: false` so Render prompts for the secret.

## Cold starts and failure handling

- The API probes `GET /health` and caches the result for
  `AI_MODEL_HEALTH_TTL_MS`.
- Inference requests use `AI_MODEL_TIMEOUT_MS`; a timeout, connection error,
  non-2xx status, malformed payload or validation failure marks the model as
  failed and immediately falls back to Cloudflare Workers AI.
- After `AI_MODEL_FAILURE_THRESHOLD` consecutive failures the API opens a
  cooldown circuit for `AI_MODEL_COOLDOWN_MS`, skipping `ai_model` calls and
  using Workers AI directly until the cooldown expires and a health probe
  succeeds.

## Rollback

- **API side:** set `AI_MODEL_ENABLED=false` (or remove `AI_MODEL_URL`) and
  redeploy `api/`. All summaries use the preserved Cloudflare Workers AI path.
- **Model side:** redeploy the previous Render build or lower
  `AI_MODEL_VERSION`; cached summaries keep their stored source metadata.
- **Data schema:** migration `0025` only adds nullable/defaulted metadata
  columns and is backward compatible with the previous API build.

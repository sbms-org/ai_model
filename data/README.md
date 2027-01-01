# Review dataset

`seed_reviews.jsonl` is a small hand-written, non-real seed corpus used for
tests, deterministic artifact generation and Docker build-time smoke training.
It contains 50 review rows across 8 providers. Two rows intentionally contain
PII (a phone number and an email address) so cleaning/filtering tests prove
those rows are dropped. Never treat the seed corpus as production training data.

## Format

One JSON object per line (or a JSON array, or `{ "reviews": [...] }`):

```json
{
  "provider_id": "plumb-01",
  "provider_name": "Abebe Plumbing",
  "review_id": "plumb-r1",
  "rating": 5,
  "comment": "…",
  "created_at": "2026-01-05T09:00:00Z"
}
```

`provider_id` and `rating` (1–5) are required. `comment` may be `null`.
`review_id` is recommended; if absent a deterministic hash is generated.

## Cleaning and PII filtering

`app/data.py` performs, deterministically:

1. Unicode NFKC normalization and control/zero-width character removal.
2. Whitespace collapsing.
3. PII detection for email, URL, `@handle`, phone numbers (9+ digits) and long
   digit sequences. For training, any review containing PII is **dropped**
   (`drop_pii=True`); for inference the comment is redacted and sentences
   containing a placeholder are never selected.
4. Short comments (< 8 chars) are cleared to `null` (rating still counts).
5. Duplicate `(provider_id, review_id)` rows are dropped.
6. Reviews are grouped by provider and sorted newest-first; train/eval splits
   are assigned by SHA-256 of `provider_id` so a provider never leaks across
   splits.

## Exporting real reviews

Export published provider reviews from the API database (no reviewer identity
is needed for summary training) and save as JSONL. Example:

```sql
SELECT
  pp.id            AS provider_id,
  pp.display_name  AS provider_name,
  r.id             AS review_id,
  r.rating         AS rating,
  r.comment        AS comment,
  DATE_FORMAT(r.created_at, '%Y-%m-%dT%H:%i:%s.000Z') AS created_at
FROM reviews r
JOIN provider_profiles pp ON pp.user_id = r.reviewee_id
WHERE r.is_published = 1;
```

Export the result with your database client's JSON lines output, place it in
`data/private/` (git-ignored), and point `train.py`/`evaluate.py` at it with
`--data`. The cleaning pipeline filters PII before tokenization or training.
Do not commit real review exports or generated `data/private/` files.

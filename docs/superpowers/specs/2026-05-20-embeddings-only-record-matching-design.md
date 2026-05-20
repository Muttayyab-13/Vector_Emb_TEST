# Embeddings-only Document Record Matching — Experiment Design

**Date:** 2026-05-20
**Status:** Approved

## Purpose

Test whether OpenAI vector embeddings, used alone with cosine similarity, are
good enough to retrieve good candidate matches between business document
records (invoices, SOA rows, credit notes, receipts).

This is **Approach 1: embeddings-only matching**. No rule-based scoring, no
separate amount / invoice-number / date / vendor matching logic. Numeric fields
are included only as text inside the embedding input.

The experiment exists to observe — before building Approach 2 (hybrid) and
Approach 3 — that embeddings likely work well for semantic description
similarity but are unreliable for exact invoice numbers, amounts, dates, and
reconciliation.

## Scope

In scope: a single self-contained Python experiment script with a synthetic
dataset and six test scenarios.

Out of scope: rule-based scoring, hybrid scoring, integration with the real
app, real document ingestion/OCR.

## Deliverables

- `embedding_match_experiment.py` — all experiment logic
- `requirements.txt` — `openai`, `python-dotenv`, `chromadb`
- `.env.example` — `OPENAI_API_KEY`, optional `EMBEDDING_MODEL`
- `README.md` — install, `.env` setup, run instructions, what to look for

## Architecture

Single script. `run_tests()` runs when the file is executed directly
(`python embedding_match_experiment.py`) — no CLI arguments.

### Components

| Function | Role |
|---|---|
| `create_dataset()` | Returns ~18 synthetic records across invoices, SOA rows, credit notes, receipts. Crafted so every test scenario has plausible candidates. |
| `record_to_embedding_text(record)` | Converts a structured record into readable, field-labeled text. Excludes `record_id` / `document_id` (identifiers must not drive semantic similarity). Numeric fields appear only as text. |
| `get_embeddings(texts)` | Batched OpenAI embeddings call. Model from `EMBEDDING_MODEL` env var, default `text-embedding-3-small`. |
| `build_embedding_index(records)` | Creates a persistent ChromaDB collection (`hnsw:space=cosine`) under `./chroma_db/`, embeds records, upserts with metadata. Re-runs skip records already stored with a matching text+model hash. |
| `find_top_matches(source_record_id, collection, top_k=5)` | Queries the collection with the source embedding, excludes the source itself, returns top-k matches with `similarity_score = 1 - cosine_distance`. |
| `run_tests()` | Runs the six test scenarios and prints JSON-like output. |

### Data flow

1. `create_dataset()` → list of record dicts.
2. `build_embedding_index()` → `record_to_embedding_text()` per record →
   `get_embeddings()` (batched) → upsert into ChromaDB collection.
3. `run_tests()` → for each test source record, `find_top_matches()` queries
   ChromaDB → prints source + top 3–5 matches.

## Record schema

Each record is a dict with: `record_id`, `document_id`, `document_type`,
`vendor_name`, `customer_name`, `invoice_number` / `reference_number`, `date`,
`description`, `line_item_description`, `quantity`, `unit_price`,
`total_amount`, `currency`, `debit`, `credit`. Fields not applicable to a
document type are left empty/None and omitted from embedding text.

## Key decisions

- **ChromaDB = storage + search.** Native `collection.query()` performs cosine
  top-k retrieval. This intentionally replaces a hand-written
  `cosine_similarity()` function; the deviation is noted in code comments.
- **Persistence.** Embeddings persist under `./chroma_db/`, so re-runs do not
  re-call the API. Cache invalidates when record text or model changes (text +
  model hash stored in metadata).
- **Fail fast.** If `OPENAI_API_KEY` is missing or the API call fails, the
  script exits with a clear, readable error. No offline fallback — keeps the
  test purely about real OpenAI embeddings.
- **Identifiers excluded** from embedding text so similarity reflects semantic
  content, not ID strings.

## Test scenarios

Designed into the synthetic dataset; each prints source + top 3–5 matches.

1. **Easy match** — invoice line item vs SOA row: similar description, shared
   context. Expect a strong top match.
2. **Same description, different amount** — does embedding still rank it high?
3. **Same amount, different description** — does embedding correctly miss it?
4. **Credit note** related to an invoice / SOA row.
5. **OCR-style invoice number typo** — `INV-10O5` vs `INV-1005`.
6. **Receipt** related to an invoice payment.

## Comments / documentation requirements

Code comments and README must state explicitly:
- This is embeddings-only matching.
- Numeric fields are included only as text inside the embedding input.
- No separate numeric / reference / date / vendor scoring is performed.
- The experiment only checks whether embeddings can retrieve good candidate
  matches, ahead of Approaches 2 and 3.

## Expected conclusion

Embeddings should work well for semantic description similarity but are
expected to be unreliable for exact invoice numbers, amounts, dates, and
reconciliation. Observing this motivates the later hybrid approaches.

# Design Spec: Reconciliation & Line-Matching Embeddings Experiment

**Date:** 2026-05-21
**Status:** Approved

## Goal

Build a new standalone script, `reconciliation_match_experiment.py`, that tests
whether OpenAI embeddings used *alone* (cosine similarity, no rule-based
scoring) can retrieve correct matches for the client's two real-world AI
matching modes:

- **Mode A — line-to-document (reconciliation):** one credit card statement
  *line item* matched against a *whole invoice document* (header + all line
  items embedded as a single blob).
- **Mode B — line-to-line:** delivery order *line items* matched against
  invoice *line items*, one row at a time.

The script auto-scores accuracy against labeled ground truth, so results are
objective rather than eyeballed.

This is a sibling experiment to the existing `embedding_match_experiment.py`
(invoice/SOA/credit-note/receipt). It deliberately stays embeddings-only:
numeric fields appear only as text inside the embedding input; there is no
amount/invoice-number/date/vendor scoring.

## Dataset

Small, hand-crafted, inline Python dicts (consistent with the existing
experiment — no CSV parsing).

### Mode A — line-to-document

- **Queries:** ~10 credit card statement lines. Terse fields: date, cryptic
  merchant descriptor, amount, currency. Credit card lines never carry an
  invoice number (true to the use case).
- **Targets:** ~7 invoices. Each invoice is embedded as **one whole-document
  blob**: header (vendor, customer, date, invoice number, total amount,
  currency) + all of its line items concatenated.
- Each credit card line carries `expected_invoice_id` — the id of the invoice
  it should match, or `None` for a deliberate no-match case.

### Mode B — line-to-line

- **Queries:** ~8 delivery order line items.
- **Targets:** ~8 invoice line items (individual rows).
- Each delivery order line carries `expected_invoice_line_id`.

### Hard cases baked in (mix of easy and hard)

Mode A:
- Clean vendor-name match (easy baseline).
- Cryptic merchant code, e.g. `AMZN MKTP US*2K4Q1` should match an invoice
  described as "Amazon Web Services – cloud hosting".
- Partial payment: credit card line amount differs from the invoice total.
- Distractor: two invoices share the same total amount.
- FX pair: a credit card line in USD vs an invoice in PKR.
- True no-match: a bank-fee line with no corresponding invoice
  (`expected_invoice_id = None`).

Mode B:
- Clean match (easy baseline).
- Near-duplicates differing only by spec (e.g. 8GB vs 16GB RAM).
- OCR / abbreviation: `Dell Mon. 24in FHD` vs "Dell 24 inch Full HD LED Monitor".
- Reworded description for the same item.
- Quantity mismatch between delivery order and invoice line.

## Components (single file: `reconciliation_match_experiment.py`)

- `create_mode_a_dataset()` — returns Mode A queries (credit card lines, each
  with `expected_invoice_id`) and targets (invoices, each with nested
  `line_items`).
- `create_mode_b_dataset()` — returns Mode B queries (delivery order lines,
  each with `expected_invoice_line_id`) and targets (invoice lines).
- `invoice_to_document_text(invoice)` — builds the Mode A whole-document blob
  from an invoice header plus its line items.
- `record_to_text(record)` — field-labeled embedding text for individual
  lines (credit card lines, delivery order lines, invoice lines).
- `build_index(records, collection_name)` — embeds records and persists them
  to ChromaDB with text-hash cache invalidation (same pattern as the existing
  experiment).
- **Reuse:** import the generic `get_embeddings` helper from
  `embedding_match_experiment.py` rather than duplicating the OpenAI call.
  All dataset and Mode A/B logic is self-contained in the new file.

## Collections & retrieval

Two ChromaDB collections, persisted in the existing `./chroma_db/`:
- `reconciliation` — Mode A (credit card lines + whole-invoice docs).
- `line_matching` — Mode B (delivery order lines + invoice lines).

Each collection holds both queries and targets, distinguished by a `role`
metadata field (`"query"` / `"target"`). Retrieval pulls a query record's
stored embedding and runs
`collection.query(query_embeddings=[emb], where={"role": "target"}, n_results=k)`.
Storing queries as well as targets keeps re-runs free of API calls.

Collections use cosine space. `similarity_score` is reported as
`1 - cosine_distance`.

## Scoring & output

For each query, retrieve top-5 target matches. Print:
- query text and its `expected` match,
- the top-5 retrieved records with similarity scores,
- a `HIT` / `MISS` verdict.

Per-mode summary: **top-1 hit rate** and **top-3 hit rate**.

A configurable module-level `NO_MATCH_THRESHOLD` handles the no-match case: if
the best similarity score for a query falls below the threshold, the script
reports "no match." For a query whose `expected` is `None`, "no match" counts
as correct. The default threshold is a placeholder to be tuned after the first
run; the script prints it so it is visible.

## Testing

`test_reconciliation_match.py` — unit tests that need no API key, covering:
- `record_to_text` produces field-labeled text and skips empty fields,
- `invoice_to_document_text` includes the header and every line item,
- the scoring logic correctly classifies HIT / MISS and the no-match case.

Mirrors the structure of the existing `test_embedding_match.py`.

## README

Add a short section to `README.md` pointing to the new script, explaining the
two modes and what each demonstrates about embeddings.

## Out of scope

- Hybrid / rule-based scoring (amount, invoice-number, date, vendor matching) —
  that is a later approach.
- Real CSV/PDF ingestion — the dataset is inline Python dicts.
- Tuning the embedding model or threshold to a target accuracy — this
  experiment only observes and reports.

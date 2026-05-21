# Embeddings-only Document Record Matching Experiment

Tests whether **OpenAI embeddings alone** (cosine similarity, no rule-based
scoring) can retrieve good candidate matches between business document
records — invoices, SOA rows, credit notes, receipts.

This is **Approach 1**. It deliberately does **not** do amount matching,
invoice-number exact matching, date matching, or vendor matching. Numeric
fields are included only as text inside the embedding input. The experiment
exists to observe how far embeddings alone get us before building Approach 2
(hybrid scoring) and Approach 3.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure `.env`

```bash
cp .env.example .env
```

Edit `.env` and set your real key:

```
OPENAI_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small   # optional; this is the default
```

## Run

```bash
python embedding_match_experiment.py
```

Embeddings are cached in `./chroma_db/`, so the first run calls the OpenAI
API and later runs are free unless a record's text or the model changes.

## Run the unit tests (no API key needed)

```bash
pytest test_embedding_match.py -v
```

## What to look for in the results

For each of the six test scenarios, check the printed `top_matches`:

- **Easy match** — the related SOA row should be rank 1 with a high score.
- **Same description, different amount** — embeddings should *still* rank the
  match high, because amounts barely affect the text. Good for recall, but
  shows embeddings ignore the amount mismatch.
- **Same amount, different description** — records that merely share the
  amount 250000 should rank *low*. Confirms embeddings match meaning, not
  numbers.
- **Credit note** — should retrieve the related HP-laptop invoice / SOA rows.
- **OCR typo (INV-10O5 vs INV-1005)** — note that any match is carried by the
  *description*, not the reference number. Embeddings do not reliably treat
  `INV-10O5` and `INV-1005` as the same identifier.
- **Receipt** — should retrieve the invoice it pays against.

**Expected conclusion:** embeddings work well for semantic description
similarity but are unreliable for exact invoice numbers, amounts, dates, and
reconciliation. That motivates the later hybrid approaches.

## Reconciliation & line-matching experiment

`reconciliation_match_experiment.py` is a sibling experiment that tests the
client's two real-world matching modes, with **auto-scored accuracy**:

- **Mode A — line-to-document (reconciliation):** each credit card statement
  line is matched against a *whole invoice document* (header + all line items
  embedded as one blob). Watch how a terse merchant string (`AMZN MKTP
  US*2K4Q1`) does or does not reach the right invoice, and how partial
  payments and FX (USD line vs PKR invoice) behave.
- **Mode B — line-to-line:** each delivery order line is matched against an
  invoice line. Watch reworded, abbreviated, and near-duplicate items
  (8GB vs 16GB RAM).

Run it:

```bash
python reconciliation_match_experiment.py
```

It prints, per query, the top-5 retrieved matches with similarity scores and a
`HIT` / `top3` / `MISS` status, then **top-1 and top-3 hit rates** per mode.
Credit card lines with no matching invoice (e.g. a card fee) are handled by
`NO_MATCH_THRESHOLD` — tune that constant after the first run by inspecting
the printed scores.

Unit tests (no API key needed):

```bash
pytest test_reconciliation_match.py -v
```

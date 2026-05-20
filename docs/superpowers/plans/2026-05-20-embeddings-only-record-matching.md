# Embeddings-only Document Record Matching — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-contained Python experiment that tests whether OpenAI embeddings alone (cosine similarity, no rule-based scoring) can retrieve good candidate matches between business document records.

**Architecture:** Single script `embedding_match_experiment.py`. A synthetic dataset of ~18 records is converted to field-labeled text, embedded via the OpenAI API, and stored in a persistent ChromaDB collection (`hnsw:space=cosine`). `find_top_matches()` uses Chroma's native `query()` for cosine top-k retrieval. `run_tests()` runs six scenarios and prints JSON-like output. A small pytest file covers the two pure (API-free) functions.

**Tech Stack:** Python 3.12, `openai` SDK, `python-dotenv`, `chromadb`, `pytest`.

---

## File Structure

- `embedding_match_experiment.py` — all experiment logic (dataset, embedding text, OpenAI calls, Chroma index, retrieval, tests)
- `test_embedding_match.py` — pytest unit tests for the two pure functions
- `requirements.txt` — dependencies
- `.env.example` — env var template
- `README.md` — install / `.env` / run instructions / what to look for

---

## Task 1: Project scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`

- [ ] **Step 1: Create `requirements.txt`**

```
openai>=1.30.0
python-dotenv>=1.0.0
chromadb>=0.5.0
pytest>=8.0.0
```

- [ ] **Step 2: Create `.env.example`**

```
# Copy this file to .env and fill in your real key.
OPENAI_API_KEY=sk-your-key-here

# Optional — defaults to text-embedding-3-small if unset.
EMBEDDING_MODEL=text-embedding-3-small
```

- [ ] **Step 3: Create `.gitignore`**

```
.env
__pycache__/
*.pyc
chroma_db/
.venv/
venv/
```

- [ ] **Step 4: Install dependencies**

Run: `python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`
Expected: all packages install without error.

- [ ] **Step 5: Commit**

```bash
git add requirements.txt .env.example .gitignore
git commit -m "chore: project scaffolding for embeddings-only matching experiment"
```

---

## Task 2: Dataset and embedding-text conversion (TDD, API-free)

**Files:**
- Create: `embedding_match_experiment.py`
- Test: `test_embedding_match.py`

- [ ] **Step 1: Write the failing tests**

Create `test_embedding_match.py`:

```python
"""Unit tests for the API-free pure functions of the experiment."""
from embedding_match_experiment import create_dataset, record_to_embedding_text, TEST_CASES


def test_dataset_record_ids_are_unique():
    records = create_dataset()
    ids = [r["record_id"] for r in records]
    assert len(ids) == len(set(ids)), "record_id values must be unique"


def test_dataset_contains_all_test_case_sources():
    records = create_dataset()
    ids = {r["record_id"] for r in records}
    for source_id, _label in TEST_CASES:
        assert source_id in ids, f"test-case source {source_id} missing from dataset"


def test_dataset_covers_all_document_types():
    records = create_dataset()
    types = {r["document_type"] for r in records}
    assert {"invoice", "soa", "credit_note", "receipt"} <= types


def test_embedding_text_is_field_labeled_and_excludes_identifiers():
    record = create_dataset()[0]
    text = record_to_embedding_text(record)
    # identifiers must NOT leak into embedding text
    assert record["record_id"] not in text
    assert str(record["document_id"]) not in text
    # field labels must be present
    assert "Document type:" in text
    assert "Description:" in text


def test_embedding_text_skips_empty_fields():
    record = {
        "record_id": "x", "document_id": "y", "document_type": "invoice",
        "vendor_name": "ABC", "customer_name": "", "description": "Test item",
    }
    text = record_to_embedding_text(record)
    assert "Customer:" not in text  # empty value skipped
    assert "Vendor: ABC" in text
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `. .venv/bin/activate && pytest test_embedding_match.py -v`
Expected: FAIL with `ModuleNotFoundError` / `ImportError` (module not yet created).

- [ ] **Step 3: Create `embedding_match_experiment.py` with the module docstring, config, dataset, and embedding-text function**

```python
"""
Embeddings-only document record matching experiment (Approach 1).

WHAT THIS IS
------------
Tests whether OpenAI vector embeddings, used ALONE with cosine similarity,
can retrieve good candidate matches between business document records
(invoices, SOA rows, credit notes, receipts).

IMPORTANT — this is EMBEDDINGS-ONLY:
  * Numeric fields (amounts, quantities, unit prices) are included ONLY as
    text inside the embedding input. They are NOT scored separately.
  * There is NO rule-based scoring: no amount matching, no invoice-number
    exact matching, no date matching, no vendor matching.
  * Retrieval is purely cosine similarity over embeddings.
  * Goal: observe whether embeddings can surface good candidate matches
    BEFORE we build Approach 2 (hybrid scoring) and Approach 3.

Expected takeaway: embeddings work well for semantic description similarity
but are unreliable for exact invoice numbers, amounts, dates, and
reconciliation.
"""
import hashlib
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Embedding model is configurable via the EMBEDDING_MODEL env var.
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

# ChromaDB persists embeddings here so re-runs do not re-call the OpenAI API.
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "document_records"


def create_dataset():
    """Return a synthetic dataset of business document records.

    The dataset is deliberately crafted so each of the six test scenarios in
    TEST_CASES has plausible candidate matches plus distractor records.
    """
    return [
        # --- Invoices ---
        {
            "record_id": "inv_1001_line_001", "document_id": "doc_inv_10231",
            "document_type": "invoice", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "INV-10231",
            "reference_number": "", "date": "2026-05-10",
            "description": "HP Laptop 15 inch Core i5",
            "line_item_description": "HP Laptop 15 inch Core i5, 8GB RAM, 512GB SSD",
            "quantity": 2, "unit_price": 125000, "total_amount": 250000,
            "currency": "PKR", "debit": "", "credit": "",
        },
        {
            "record_id": "inv_1002_line_001", "document_id": "doc_inv_10245",
            "document_type": "invoice", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "INV-10245",
            "reference_number": "", "date": "2026-05-12",
            "description": "Dell Monitor 24 inch",
            "line_item_description": "Dell 24 inch Full HD LED Monitor",
            "quantity": 3, "unit_price": 15000, "total_amount": 45000,
            "currency": "PKR", "debit": "", "credit": "",
        },
        {
            "record_id": "inv_1003_line_001", "document_id": "doc_inv_10260",
            "document_type": "invoice", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "INV-10260",
            "reference_number": "", "date": "2026-05-15",
            "description": "Ergonomic office chair",
            "line_item_description": "Ergonomic mesh office chair with lumbar support",
            "quantity": 10, "unit_price": 25000, "total_amount": 250000,
            "currency": "PKR", "debit": "", "credit": "",
        },
        {
            "record_id": "inv_1005_line_001", "document_id": "doc_inv_1005",
            "document_type": "invoice", "vendor_name": "Metro Supplies",
            "customer_name": "XYZ Company", "invoice_number": "INV-1005",
            "reference_number": "", "date": "2026-04-20",
            "description": "A4 printing paper cartons",
            "line_item_description": "A4 80gsm printing paper, 5 reams per carton",
            "quantity": 20, "unit_price": 4000, "total_amount": 80000,
            "currency": "PKR", "debit": "", "credit": "",
        },
        {
            "record_id": "inv_1006_line_001", "document_id": "doc_inv_77001",
            "document_type": "invoice", "vendor_name": "Tech World",
            "customer_name": "ABC Corp", "invoice_number": "INV-77001",
            "reference_number": "", "date": "2026-03-01",
            "description": "Wireless mouse and keyboard combo",
            "line_item_description": "Logitech wireless mouse and keyboard combo",
            "quantity": 50, "unit_price": 5000, "total_amount": 250000,
            "currency": "PKR", "debit": "", "credit": "",
        },
        {
            "record_id": "inv_1007_line_001", "document_id": "doc_inv_88002",
            "document_type": "invoice", "vendor_name": "Green Foods",
            "customer_name": "Cafe Bistro", "invoice_number": "INV-88002",
            "reference_number": "", "date": "2026-02-14",
            "description": "Catering services for corporate event",
            "line_item_description": "Full-day catering for 100 guests",
            "quantity": 1, "unit_price": 180000, "total_amount": 180000,
            "currency": "PKR", "debit": "", "credit": "",
        },
        {
            "record_id": "inv_1008_line_001", "document_id": "doc_inv_10231",
            "document_type": "invoice", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "INV-10231",
            "reference_number": "", "date": "2026-05-10",
            "description": "HP Laptop carry case and accessories",
            "line_item_description": "Laptop bag and cooling pad for HP 15 inch laptop",
            "quantity": 2, "unit_price": 6000, "total_amount": 12000,
            "currency": "PKR", "debit": "", "credit": "",
        },
        # --- SOA rows ---
        {
            "record_id": "soa_3001_row_001", "document_id": "doc_soa_3001",
            "document_type": "soa", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "",
            "reference_number": "INV-10231", "date": "2026-05-10",
            "description": "Laptop purchase invoice - HP 15 Core i5",
            "line_item_description": "", "quantity": "", "unit_price": "",
            "total_amount": 250000, "currency": "PKR",
            "debit": 250000, "credit": "",
        },
        {
            "record_id": "soa_3001_row_002", "document_id": "doc_soa_3001",
            "document_type": "soa", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "",
            "reference_number": "INV-10245", "date": "2026-05-12",
            "description": "Dell Monitor 24 inch supply",
            "line_item_description": "", "quantity": "", "unit_price": "",
            "total_amount": 90000, "currency": "PKR",
            "debit": 90000, "credit": "",
        },
        {
            "record_id": "soa_3001_row_003", "document_id": "doc_soa_3001",
            "document_type": "soa", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "",
            "reference_number": "INV-10260", "date": "2026-05-15",
            "description": "Ergonomic office chairs supply",
            "line_item_description": "", "quantity": "", "unit_price": "",
            "total_amount": 250000, "currency": "PKR",
            "debit": 250000, "credit": "",
        },
        {
            "record_id": "soa_3001_row_004", "document_id": "doc_soa_3001",
            "document_type": "soa", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "",
            "reference_number": "CN-501", "date": "2026-05-18",
            "description": "Credit note - returned HP laptop",
            "line_item_description": "", "quantity": "", "unit_price": "",
            "total_amount": 125000, "currency": "PKR",
            "debit": "", "credit": 125000,
        },
        {
            "record_id": "soa_3001_row_005", "document_id": "doc_soa_3001",
            "document_type": "soa", "vendor_name": "Metro Supplies",
            "customer_name": "XYZ Company", "invoice_number": "",
            "reference_number": "INV-10O5", "date": "2026-04-20",
            "description": "A4 printing paper cartons supply",
            "line_item_description": "", "quantity": "", "unit_price": "",
            "total_amount": 80000, "currency": "PKR",
            "debit": 80000, "credit": "",
        },
        {
            "record_id": "soa_3002_row_001", "document_id": "doc_soa_3002",
            "document_type": "soa", "vendor_name": "Tech World",
            "customer_name": "ABC Corp", "invoice_number": "",
            "reference_number": "INV-77001", "date": "2026-03-01",
            "description": "Wireless mouse keyboard combo supply",
            "line_item_description": "", "quantity": "", "unit_price": "",
            "total_amount": 250000, "currency": "PKR",
            "debit": 250000, "credit": "",
        },
        # --- Credit notes ---
        {
            "record_id": "cn_2001_line_001", "document_id": "doc_cn_501",
            "document_type": "credit_note", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "",
            "reference_number": "CN-501", "date": "2026-05-18",
            "description": "Credit note for returned HP Laptop 15 inch Core i5",
            "line_item_description": "Return of 1 x HP Laptop 15 inch Core i5",
            "quantity": 1, "unit_price": 125000, "total_amount": 125000,
            "currency": "PKR", "debit": "", "credit": 125000,
        },
        {
            "record_id": "cn_2002_line_001", "document_id": "doc_cn_777",
            "document_type": "credit_note", "vendor_name": "Tech World",
            "customer_name": "ABC Corp", "invoice_number": "",
            "reference_number": "CN-777", "date": "2026-03-05",
            "description": "Credit note for damaged wireless keyboard",
            "line_item_description": "Return of 1 x damaged wireless keyboard",
            "quantity": 1, "unit_price": 5000, "total_amount": 5000,
            "currency": "PKR", "debit": "", "credit": 5000,
        },
        # --- Receipts ---
        {
            "record_id": "rcpt_4001_line_001", "document_id": "doc_rcpt_9001",
            "document_type": "receipt", "vendor_name": "ABC Traders",
            "customer_name": "XYZ Company", "invoice_number": "INV-10231",
            "reference_number": "RCPT-9001", "date": "2026-05-20",
            "description": "Payment received against invoice INV-10231 for HP Laptop",
            "line_item_description": "Cash receipt for HP Laptop 15 inch Core i5 purchase",
            "quantity": "", "unit_price": "", "total_amount": 250000,
            "currency": "PKR", "debit": "", "credit": 250000,
        },
        {
            "record_id": "rcpt_4002_line_001", "document_id": "doc_rcpt_9002",
            "document_type": "receipt", "vendor_name": "Metro Supplies",
            "customer_name": "XYZ Company", "invoice_number": "INV-1005",
            "reference_number": "RCPT-9002", "date": "2026-04-25",
            "description": "Payment received for A4 printing paper cartons",
            "line_item_description": "Cash receipt for A4 80gsm printing paper purchase",
            "quantity": "", "unit_price": "", "total_amount": 80000,
            "currency": "PKR", "debit": "", "credit": 80000,
        },
    ]


# Field order + human-readable labels used to build embedding text.
# NOTE: record_id and document_id are intentionally NOT in this list —
# identifiers must not drive semantic similarity.
_FIELD_LABELS = [
    ("document_type", "Document type"),
    ("vendor_name", "Vendor"),
    ("customer_name", "Customer"),
    ("invoice_number", "Invoice number"),
    ("reference_number", "Reference number"),
    ("date", "Date"),
    ("description", "Description"),
    ("line_item_description", "Line item"),
    ("quantity", "Quantity"),
    ("unit_price", "Unit price"),
    ("total_amount", "Total amount"),
    ("currency", "Currency"),
    ("debit", "Debit"),
    ("credit", "Credit"),
]


def record_to_embedding_text(record):
    """Convert a structured record into readable, field-labeled embedding text.

    NOTE (embeddings-only): numeric fields (quantity, unit_price, total_amount,
    debit, credit) are emitted here as PLAIN TEXT only. They are NOT scored
    separately anywhere in this experiment. Identifiers (record_id,
    document_id) are excluded so similarity reflects semantic content.
    """
    lines = []
    for key, label in _FIELD_LABELS:
        value = record.get(key)
        if value is None or value == "":
            continue  # skip fields not applicable to this document type
        lines.append(f"{label}: {value}")
    return "\n".join(lines)


# Six test scenarios. Each tuple: (source record_id, scenario description).
TEST_CASES = [
    ("inv_1001_line_001",
     "Easy match: invoice line item vs SOA row (similar description, shared context)"),
    ("inv_1002_line_001",
     "Same description, different amount (invoice 45000 vs SOA 90000)"),
    ("inv_1003_line_001",
     "Same amount, different description (several unrelated records also total 250000)"),
    ("cn_2001_line_001",
     "Credit note related to an invoice / SOA row"),
    ("soa_3001_row_005",
     "OCR-style invoice number typo (SOA ref INV-10O5 vs invoice INV-1005)"),
    ("rcpt_4001_line_001",
     "Receipt related to an invoice payment"),
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `. .venv/bin/activate && pytest test_embedding_match.py -v`
Expected: all 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add embedding_match_experiment.py test_embedding_match.py
git commit -m "feat: synthetic dataset and field-labeled embedding-text conversion"
```

---

## Task 3: OpenAI embeddings and ChromaDB index

**Files:**
- Modify: `embedding_match_experiment.py` (append functions)

- [ ] **Step 1: Append the OpenAI client, embeddings, and index functions to `embedding_match_experiment.py`**

Add these imports near the top (after `from dotenv import load_dotenv`):

```python
import chromadb
from openai import OpenAI
```

Append at the end of the file (before any `if __name__` block — none exists yet):

```python
def _get_openai_client():
    """Return an OpenAI client, failing fast with a clear message if unconfigured."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit(
            "ERROR: OPENAI_API_KEY not found.\n"
            "Copy .env.example to .env and add your real OpenAI API key."
        )
    return OpenAI(api_key=api_key)


def get_embedding(text):
    """Return the embedding vector for a single text string."""
    return get_embeddings([text])[0]


def get_embeddings(texts):
    """Return embedding vectors for a list of texts in one batched API call.

    Uses the OpenAI model named by EMBEDDING_MODEL (default
    text-embedding-3-small). Fails fast with a clear message on any API error.
    """
    client = _get_openai_client()
    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    except Exception as exc:  # network / auth / quota errors
        sys.exit(f"ERROR: OpenAI embeddings request failed: {exc}")
    return [item.embedding for item in response.data]


def _text_hash(text):
    """Stable hash of embedding text + model, used to cache-invalidate Chroma."""
    return hashlib.sha256(f"{EMBEDDING_MODEL}\n{text}".encode("utf-8")).hexdigest()


def build_embedding_index(records):
    """Embed all records and store them in a persistent ChromaDB collection.

    The collection uses cosine space. Records already stored with a matching
    text+model hash are reused (no API call), so re-runs are free unless a
    record's text or the model changed.
    """
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for retrieval
    )

    existing = collection.get()
    existing_hash = {
        rid: (md or {}).get("text_hash")
        for rid, md in zip(existing["ids"], existing["metadatas"] or [])
    }

    ids, embed_texts, documents, metadatas = [], [], [], []
    for rec in records:
        text = record_to_embedding_text(rec)
        text_hash = _text_hash(text)
        if existing_hash.get(rec["record_id"]) == text_hash:
            continue  # already embedded with current text + model
        ids.append(rec["record_id"])
        embed_texts.append(text)
        documents.append(text)
        total = rec.get("total_amount")
        metadatas.append({
            "text_hash": text_hash,
            "document_type": rec.get("document_type", ""),
            # Chroma metadata cannot be None — fall back to "" / line item.
            "description": rec.get("description") or rec.get("line_item_description") or "",
            "total_amount": total if isinstance(total, (int, float)) else "",
        })

    if ids:
        embeddings = get_embeddings(embed_texts)
        collection.upsert(
            ids=ids, embeddings=embeddings,
            documents=documents, metadatas=metadatas,
        )
        print(f"Embedded {len(ids)} new/changed record(s); "
              f"{len(records) - len(ids)} reused from Chroma cache.")
    else:
        print(f"All {len(records)} records reused from Chroma cache (no API calls).")
    return collection
```

- [ ] **Step 2: Verify the file imports cleanly**

Run: `. .venv/bin/activate && python -c "import embedding_match_experiment"`
Expected: no output, no error (import succeeds; no API call happens at import time).

- [ ] **Step 3: Re-run the pure-function tests to confirm nothing broke**

Run: `. .venv/bin/activate && pytest test_embedding_match.py -v`
Expected: all 5 tests still PASS.

- [ ] **Step 4: Commit**

```bash
git add embedding_match_experiment.py
git commit -m "feat: OpenAI batched embeddings and persistent ChromaDB index"
```

---

## Task 4: Retrieval and test runner

**Files:**
- Modify: `embedding_match_experiment.py` (append functions + entry point)

- [ ] **Step 1: Append `find_top_matches`, `run_tests`, and the entry point to `embedding_match_experiment.py`**

```python
def find_top_matches(source_record_id, collection, top_k=5):
    """Return the top-k most similar records to one source record.

    Retrieval is EMBEDDINGS-ONLY: it uses cosine similarity over the OpenAI
    embeddings stored in ChromaDB. No amount / invoice-number / date / vendor
    scoring is applied. The source record itself is excluded from results.
    similarity_score is reported as (1 - cosine_distance).
    """
    source = collection.get(
        ids=[source_record_id],
        include=["embeddings", "metadatas"],
    )
    if not source["ids"]:
        raise ValueError(f"Source record '{source_record_id}' not found in index.")
    source_embedding = source["embeddings"][0]
    source_meta = source["metadatas"][0]

    # Query one extra result so we can drop the source record itself.
    result = collection.query(
        query_embeddings=[source_embedding],
        n_results=top_k + 1,
    )

    matches = []
    for rid, distance, meta in zip(
        result["ids"][0], result["distances"][0], result["metadatas"][0]
    ):
        if rid == source_record_id:
            continue  # exclude self
        matches.append({
            "rank": len(matches) + 1,
            "record_id": rid,
            "document_type": meta.get("document_type", ""),
            "similarity_score": round(1 - distance, 4),
            "description": meta.get("description", ""),
            "total_amount": meta.get("total_amount", ""),
        })
        if len(matches) == top_k:
            break

    return {
        "source_record": {
            "record_id": source_record_id,
            "document_type": source_meta.get("document_type", ""),
            "description": source_meta.get("description", ""),
            "total_amount": source_meta.get("total_amount", ""),
        },
        "top_matches": matches,
    }


def run_tests():
    """Run all six test scenarios and print JSON-like results.

    This is an EMBEDDINGS-ONLY experiment. The results show what cosine
    similarity over embeddings retrieves, with NO rule-based scoring. The
    purpose is to observe — before building Approach 2 (hybrid) and Approach
    3 — whether embeddings alone surface good candidate matches.
    """
    records = create_dataset()
    collection = build_embedding_index(records)

    print("\n" + "=" * 72)
    print("EMBEDDINGS-ONLY MATCHING EXPERIMENT — RESULTS")
    print(f"Model: {EMBEDDING_MODEL}  |  Retrieval: cosine similarity only")
    print("No amount / invoice-number / date / vendor scoring is applied.")
    print("=" * 72)

    for source_id, label in TEST_CASES:
        print(f"\n### TEST: {label}")
        result = find_top_matches(source_id, collection, top_k=5)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run_tests()
```

- [ ] **Step 2: Verify the file still imports cleanly**

Run: `. .venv/bin/activate && python -c "import embedding_match_experiment"`
Expected: no output, no error.

- [ ] **Step 3: Re-run the pure-function tests**

Run: `. .venv/bin/activate && pytest test_embedding_match.py -v`
Expected: all 5 tests still PASS.

- [ ] **Step 4: Commit**

```bash
git add embedding_match_experiment.py
git commit -m "feat: embeddings-only top-k retrieval and six-scenario test runner"
```

---

## Task 5: README and full experiment run

**Files:**
- Create: `README.md`

- [ ] **Step 1: Create `README.md`**

```markdown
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
```

- [ ] **Step 2: Run the unit tests**

Run: `. .venv/bin/activate && pytest test_embedding_match.py -v`
Expected: all 5 tests PASS.

- [ ] **Step 3: Run the full experiment**

Run: `. .venv/bin/activate && python embedding_match_experiment.py`
Expected: prints the embedding/cache summary line, then six `### TEST:` blocks
each with a JSON `source_record` + `top_matches` array. Requires a valid
`OPENAI_API_KEY` in `.env`. If the key is missing, the script exits with the
clear `ERROR: OPENAI_API_KEY not found.` message — that is correct fail-fast
behavior.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: README with install, config, run, and result-reading guide"
```

---

## Self-Review Notes

- **Spec coverage:** dataset/4 doc types (Task 2), record schema fields (Task 2),
  `record_to_embedding_text` (Task 2), `get_embedding`/`get_embeddings` (Task 3),
  `build_embedding_index` (Task 3), `find_top_matches` + self-exclusion + JSON
  output (Task 4), `run_tests` + 6 scenarios (Task 4), embeddings-only comments
  (Tasks 2–4), README (Task 5) — all covered.
- **Deviation noted:** spec req 6/12 listed a hand-written `cosine_similarity()`;
  per the user's decision Chroma performs cosine search natively, so that
  function is intentionally omitted and the deviation is documented in
  `find_top_matches`' docstring.
- **Type consistency:** `EMBEDDING_MODEL`, `CHROMA_DIR`, `COLLECTION_NAME`,
  `TEST_CASES`, `_FIELD_LABELS` defined once and reused consistently;
  `get_embedding` delegates to `get_embeddings`.
```

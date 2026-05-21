# Reconciliation & Line-Matching Embeddings Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone script that tests whether OpenAI embeddings alone can match records in two modes — credit card line → whole invoice, and delivery order line → invoice line — with auto-scored accuracy.

**Architecture:** A new file `reconciliation_match_experiment.py` holds two inline datasets, text-conversion functions, a pure scoring function, and a ChromaDB-backed retrieval runner. It reuses the `get_embeddings` helper from the existing `embedding_match_experiment.py`. A companion `test_reconciliation_match.py` covers the API-free pure functions.

**Tech Stack:** Python 3, OpenAI embeddings (`text-embedding-3-small`), ChromaDB (persistent, cosine space), pytest.

---

## File Structure

- **Create `reconciliation_match_experiment.py`** — the whole experiment: datasets, text conversion, scoring, indexing, retrieval, runner.
- **Create `test_reconciliation_match.py`** — unit tests for the API-free pure functions (`create_mode_a_dataset`, `create_mode_b_dataset`, `record_to_text`, `invoice_to_document_text`, `evaluate_query`).
- **Modify `README.md`** — add a section describing the new script and its two modes.

No existing files change behavior. `get_embeddings` and `EMBEDDING_MODEL` are imported from `embedding_match_experiment.py` unchanged.

---

## Task 1: Mode A dataset (credit card lines + invoices)

**Files:**
- Create: `reconciliation_match_experiment.py`
- Test: `test_reconciliation_match.py`

- [ ] **Step 1: Write the failing test**

Create `test_reconciliation_match.py`:

```python
"""Unit tests for the API-free pure functions of the reconciliation experiment."""
from reconciliation_match_experiment import create_mode_a_dataset


def test_mode_a_record_ids_unique():
    data = create_mode_a_dataset()
    ids = ([r["record_id"] for r in data["queries"]]
           + [r["record_id"] for r in data["targets"]])
    assert len(ids) == len(set(ids)), "record_id values must be unique"


def test_mode_a_expected_ids_resolve():
    data = create_mode_a_dataset()
    target_ids = {t["record_id"] for t in data["targets"]}
    for q in data["queries"]:
        exp = q["expected_invoice_id"]
        assert exp is None or exp in target_ids, f"{q['record_id']} -> {exp}"


def test_mode_a_has_a_no_match_case():
    data = create_mode_a_dataset()
    assert any(q["expected_invoice_id"] is None for q in data["queries"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest test_reconciliation_match.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reconciliation_match_experiment'`

- [ ] **Step 3: Write minimal implementation**

Create `reconciliation_match_experiment.py`:

```python
"""
Reconciliation & line-matching embeddings experiment.

WHAT THIS IS
------------
Tests whether OpenAI vector embeddings, used ALONE with cosine similarity,
can retrieve correct matches for two real-world AI matching modes:

  MODE A (line-to-document): a credit card statement line item is matched
  against a WHOLE invoice document (header + all line items, embedded as a
  single blob). This is the reconciliation use case.

  MODE B (line-to-line): a delivery order line item is matched against an
  invoice line item, one row at a time.

This is EMBEDDINGS-ONLY: numeric fields appear only as text inside the
embedding input; there is NO amount / invoice-number / date / vendor scoring.
Each query carries a labeled ground-truth answer, so accuracy is auto-scored.

Sibling experiment to embedding_match_experiment.py (invoice/SOA matching).
"""


def create_mode_a_dataset():
    """Mode A — line-to-document (reconciliation).

    Queries are credit card statement lines (terse: merchant, date, amount).
    Targets are invoices, each embedded later as one whole-document blob.
    Each query carries `expected_invoice_id` (None = deliberate no-match).
    """
    queries = [
        {"record_id": "cc_line_001", "date": "2026-05-10",
         "merchant": "ABC TRADERS PMT", "amount": 250000, "currency": "PKR",
         "expected_invoice_id": "inv_doc_001"},
        {"record_id": "cc_line_002", "date": "2026-05-03",
         "merchant": "AMZN MKTP US*2K4Q1", "amount": 540.00, "currency": "USD",
         "expected_invoice_id": "inv_doc_002"},
        {"record_id": "cc_line_003", "date": "2026-04-20",
         "merchant": "METRO SUPPLIES", "amount": 80000, "currency": "PKR",
         "expected_invoice_id": "inv_doc_003"},
        {"record_id": "cc_line_004", "date": "2026-02-14",
         "merchant": "GREEN FOODS CATERING", "amount": 650.00,
         "currency": "USD", "expected_invoice_id": "inv_doc_004"},
        {"record_id": "cc_line_005", "date": "2026-03-01",
         "merchant": "TECHWORLD ONLINE", "amount": 250000, "currency": "PKR",
         "expected_invoice_id": "inv_doc_005"},
        {"record_id": "cc_line_006", "date": "2026-05-15",
         "merchant": "OFFICE DEPOT #1182", "amount": 60000, "currency": "PKR",
         "expected_invoice_id": "inv_doc_007"},
        {"record_id": "cc_line_007", "date": "2026-05-05",
         "merchant": "CITY POWER UTILITY", "amount": 35000, "currency": "PKR",
         "expected_invoice_id": "inv_doc_006"},
        {"record_id": "cc_line_008", "date": "2026-05-01",
         "merchant": "MONTHLY CARD FEE", "amount": 1500, "currency": "PKR",
         "expected_invoice_id": None},
        {"record_id": "cc_line_009", "date": "2026-05-03",
         "merchant": "FX INTL TXN FEE", "amount": 45, "currency": "USD",
         "expected_invoice_id": None},
        {"record_id": "cc_line_010", "date": "2026-05-22",
         "merchant": "OFFICE DEPOT #1182", "amount": 65000, "currency": "PKR",
         "expected_invoice_id": "inv_doc_007"},
    ]
    targets = [
        {"record_id": "inv_doc_001", "vendor_name": "ABC Traders",
         "customer_name": "XYZ Company", "invoice_number": "INV-10231",
         "date": "2026-05-10", "total_amount": 250000, "currency": "PKR",
         "line_items": [
             {"description": "HP Laptop 15 inch Core i5, 8GB RAM, 512GB SSD",
              "quantity": 2, "unit_price": 125000, "amount": 250000},
         ]},
        {"record_id": "inv_doc_002", "vendor_name": "Amazon Web Services",
         "customer_name": "XYZ Company", "invoice_number": "AWS-558120",
         "date": "2026-05-01", "total_amount": 540.00, "currency": "USD",
         "line_items": [
             {"description": "Cloud hosting - EC2 compute, May 2026",
              "quantity": 1, "unit_price": 420.00, "amount": 420.00},
             {"description": "Cloud storage - S3, May 2026",
              "quantity": 1, "unit_price": 120.00, "amount": 120.00},
         ]},
        {"record_id": "inv_doc_003", "vendor_name": "Metro Supplies",
         "customer_name": "XYZ Company", "invoice_number": "INV-1005",
         "date": "2026-04-20", "total_amount": 80000, "currency": "PKR",
         "line_items": [
             {"description": "A4 80gsm printing paper, 5 reams per carton",
              "quantity": 20, "unit_price": 4000, "amount": 80000},
         ]},
        {"record_id": "inv_doc_004", "vendor_name": "Green Foods",
         "customer_name": "Cafe Bistro", "invoice_number": "INV-88002",
         "date": "2026-02-14", "total_amount": 180000, "currency": "PKR",
         "line_items": [
             {"description": "Full-day catering for 100 guests",
              "quantity": 1, "unit_price": 180000, "amount": 180000},
         ]},
        {"record_id": "inv_doc_005", "vendor_name": "Tech World",
         "customer_name": "ABC Corp", "invoice_number": "INV-77001",
         "date": "2026-03-01", "total_amount": 250000, "currency": "PKR",
         "line_items": [
             {"description": "Logitech wireless mouse and keyboard combo",
              "quantity": 50, "unit_price": 5000, "amount": 250000},
         ]},
        {"record_id": "inv_doc_006", "vendor_name": "City Power Co",
         "customer_name": "XYZ Company", "invoice_number": "CPC-300912",
         "date": "2026-05-04", "total_amount": 35000, "currency": "PKR",
         "line_items": [
             {"description": "Electricity consumption charges, April 2026",
              "quantity": 1, "unit_price": 35000, "amount": 35000},
         ]},
        {"record_id": "inv_doc_007", "vendor_name": "Office Depot",
         "customer_name": "XYZ Company", "invoice_number": "OD-44120",
         "date": "2026-05-15", "total_amount": 125000, "currency": "PKR",
         "line_items": [
             {"description": "Ergonomic mesh office chair with lumbar support",
              "quantity": 5, "unit_price": 25000, "amount": 125000},
         ]},
    ]
    return {"queries": queries, "targets": targets}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest test_reconciliation_match.py -v`
Expected: PASS — 3 tests pass.

- [ ] **Step 5: Commit**

```bash
git add reconciliation_match_experiment.py test_reconciliation_match.py
git commit -m "$(cat <<'EOF'
feat: Mode A dataset — credit card lines and whole-invoice targets

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Mode B dataset (delivery order lines + invoice lines)

**Files:**
- Modify: `reconciliation_match_experiment.py`
- Test: `test_reconciliation_match.py`

- [ ] **Step 1: Write the failing test**

Append to `test_reconciliation_match.py`:

```python
from reconciliation_match_experiment import create_mode_b_dataset


def test_mode_b_record_ids_unique():
    data = create_mode_b_dataset()
    ids = ([r["record_id"] for r in data["queries"]]
           + [r["record_id"] for r in data["targets"]])
    assert len(ids) == len(set(ids)), "record_id values must be unique"


def test_mode_b_expected_ids_resolve():
    data = create_mode_b_dataset()
    target_ids = {t["record_id"] for t in data["targets"]}
    for q in data["queries"]:
        exp = q["expected_invoice_line_id"]
        assert exp in target_ids, f"{q['record_id']} -> {exp}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest test_reconciliation_match.py -v`
Expected: FAIL — `ImportError: cannot import name 'create_mode_b_dataset'`

- [ ] **Step 3: Write minimal implementation**

Append to `reconciliation_match_experiment.py` (after `create_mode_a_dataset`):

```python
def create_mode_b_dataset():
    """Mode B — line-to-line.

    Queries are delivery order line items; targets are invoice line items.
    Each query carries `expected_invoice_line_id`. The data deliberately mixes
    easy matches with reworded, abbreviated, and near-duplicate hard cases.
    """
    queries = [
        {"record_id": "do_line_001",
         "description": "HP Laptop 15in Core i5 8GB/512GB SSD",
         "quantity": 2, "unit": "pcs",
         "expected_invoice_line_id": "inv_line_001"},
        {"record_id": "do_line_002",
         "description": "HP Laptop 15in Core i7 16GB/1TB SSD",
         "quantity": 1, "unit": "pcs",
         "expected_invoice_line_id": "inv_line_002"},
        {"record_id": "do_line_003",
         "description": "Dell Mon. 24in FHD LED",
         "quantity": 3, "unit": "pcs",
         "expected_invoice_line_id": "inv_line_003"},
        {"record_id": "do_line_004",
         "description": "Office chair, ergonomic mesh w/ lumbar",
         "quantity": 8, "unit": "pcs",
         "expected_invoice_line_id": "inv_line_004"},
        {"record_id": "do_line_005",
         "description": "Printing paper A4 80gsm (carton of 5 reams)",
         "quantity": 20, "unit": "cartons",
         "expected_invoice_line_id": "inv_line_005"},
        {"record_id": "do_line_006",
         "description": "Wireless mouse + keyboard combo (Logitech)",
         "quantity": 50, "unit": "sets",
         "expected_invoice_line_id": "inv_line_006"},
        {"record_id": "do_line_007",
         "description": "Laptop charger USB-C 65 watt",
         "quantity": 5, "unit": "pcs",
         "expected_invoice_line_id": "inv_line_007"},
        {"record_id": "do_line_008",
         "description": "HDMI cable 2 metre 4K",
         "quantity": 15, "unit": "pcs",
         "expected_invoice_line_id": "inv_line_008"},
    ]
    targets = [
        {"record_id": "inv_line_001",
         "description": "HP Laptop 15 inch Core i5, 8GB RAM, 512GB SSD",
         "quantity": 2, "unit_price": 125000, "amount": 250000},
        {"record_id": "inv_line_002",
         "description": "HP Laptop 15 inch Core i7, 16GB RAM, 1TB SSD",
         "quantity": 1, "unit_price": 180000, "amount": 180000},
        {"record_id": "inv_line_003",
         "description": "Dell 24 inch Full HD LED Monitor",
         "quantity": 3, "unit_price": 15000, "amount": 45000},
        {"record_id": "inv_line_004",
         "description": "Ergonomic mesh office chair with lumbar support",
         "quantity": 10, "unit_price": 25000, "amount": 250000},
        {"record_id": "inv_line_005",
         "description": "A4 80gsm printing paper, 5 reams per carton",
         "quantity": 20, "unit_price": 4000, "amount": 80000},
        {"record_id": "inv_line_006",
         "description": "Logitech wireless mouse and keyboard combo",
         "quantity": 50, "unit_price": 5000, "amount": 250000},
        {"record_id": "inv_line_007",
         "description": "USB-C 65W laptop charger adapter",
         "quantity": 5, "unit_price": 6000, "amount": 30000},
        {"record_id": "inv_line_008",
         "description": "HDMI cable 2m, 4K support",
         "quantity": 15, "unit_price": 1200, "amount": 18000},
    ]
    return {"queries": queries, "targets": targets}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest test_reconciliation_match.py -v`
Expected: PASS — 5 tests pass.

- [ ] **Step 5: Commit**

```bash
git add reconciliation_match_experiment.py test_reconciliation_match.py
git commit -m "$(cat <<'EOF'
feat: Mode B dataset — delivery order lines and invoice line targets

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: `record_to_text` — field-labeled embedding text for line records

**Files:**
- Modify: `reconciliation_match_experiment.py`
- Test: `test_reconciliation_match.py`

- [ ] **Step 1: Write the failing test**

Append to `test_reconciliation_match.py`:

```python
from reconciliation_match_experiment import record_to_text


def test_record_to_text_is_field_labeled():
    cc_line = create_mode_a_dataset()["queries"][0]
    text = record_to_text(cc_line)
    assert "Merchant: ABC TRADERS PMT" in text
    assert "Amount: 250000" in text


def test_record_to_text_excludes_ids_and_expected():
    cc_line = create_mode_a_dataset()["queries"][0]
    text = record_to_text(cc_line)
    assert cc_line["record_id"] not in text
    assert "expected" not in text.lower()


def test_record_to_text_skips_empty_fields():
    record = {"record_id": "x", "merchant": "ACME", "currency": ""}
    text = record_to_text(record)
    assert "Merchant: ACME" in text
    assert "Currency:" not in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest test_reconciliation_match.py -v`
Expected: FAIL — `ImportError: cannot import name 'record_to_text'`

- [ ] **Step 3: Write minimal implementation**

Append to `reconciliation_match_experiment.py` (after `create_mode_b_dataset`):

```python
# Field order + human-readable labels for building line-record embedding text.
# Keys not in this list (record_id, expected_*, line_items, role) are excluded
# so identifiers and ground-truth labels never drive semantic similarity.
_FIELD_LABELS = [
    ("merchant", "Merchant"),
    ("vendor_name", "Vendor"),
    ("customer_name", "Customer"),
    ("invoice_number", "Invoice number"),
    ("date", "Date"),
    ("description", "Description"),
    ("quantity", "Quantity"),
    ("unit", "Unit"),
    ("unit_price", "Unit price"),
    ("amount", "Amount"),
    ("total_amount", "Total amount"),
    ("currency", "Currency"),
]


def record_to_text(record):
    """Convert a single line record into readable, field-labeled embedding text.

    Used for credit card lines, delivery order lines, and invoice line items.
    Numeric fields are emitted as plain text only (embeddings-only — they are
    not scored separately). Identifiers and `expected_*` keys are excluded.
    """
    lines = []
    for key, label in _FIELD_LABELS:
        value = record.get(key)
        if value is None or value == "":
            continue
        lines.append(f"{label}: {value}")
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest test_reconciliation_match.py -v`
Expected: PASS — 8 tests pass.

- [ ] **Step 5: Commit**

```bash
git add reconciliation_match_experiment.py test_reconciliation_match.py
git commit -m "$(cat <<'EOF'
feat: field-labeled embedding text for line records

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: `invoice_to_document_text` — whole-document blob for Mode A targets

**Files:**
- Modify: `reconciliation_match_experiment.py`
- Test: `test_reconciliation_match.py`

- [ ] **Step 1: Write the failing test**

Append to `test_reconciliation_match.py`:

```python
from reconciliation_match_experiment import invoice_to_document_text


def test_invoice_document_text_includes_header():
    inv = create_mode_a_dataset()["targets"][0]  # inv_doc_001
    text = invoice_to_document_text(inv)
    assert "Vendor: ABC Traders" in text
    assert "Invoice number: INV-10231" in text
    assert "Total amount: 250000" in text


def test_invoice_document_text_includes_every_line_item():
    # inv_doc_002 has two line items — both must appear in the blob.
    inv = next(t for t in create_mode_a_dataset()["targets"]
               if t["record_id"] == "inv_doc_002")
    text = invoice_to_document_text(inv)
    for line_item in inv["line_items"]:
        assert line_item["description"] in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest test_reconciliation_match.py -v`
Expected: FAIL — `ImportError: cannot import name 'invoice_to_document_text'`

- [ ] **Step 3: Write minimal implementation**

Append to `reconciliation_match_experiment.py` (after `record_to_text`):

```python
# Header fields emitted for a whole-invoice document blob, in order.
_INVOICE_HEADER_LABELS = [
    ("vendor_name", "Vendor"),
    ("customer_name", "Customer"),
    ("invoice_number", "Invoice number"),
    ("date", "Date"),
    ("total_amount", "Total amount"),
    ("currency", "Currency"),
]


def invoice_to_document_text(invoice):
    """Convert a whole invoice into one embedding-text blob (Mode A target).

    The blob is the invoice header followed by every line item, so a terse
    credit card statement line can be matched against the full document.
    """
    lines = ["Document type: invoice"]
    for key, label in _INVOICE_HEADER_LABELS:
        value = invoice.get(key)
        if value is None or value == "":
            continue
        lines.append(f"{label}: {value}")
    lines.append("Line items:")
    for item in invoice.get("line_items", []):
        lines.append(
            f"- {item['description']}, quantity {item['quantity']}, "
            f"unit price {item['unit_price']}, amount {item['amount']}"
        )
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest test_reconciliation_match.py -v`
Expected: PASS — 10 tests pass.

- [ ] **Step 5: Commit**

```bash
git add reconciliation_match_experiment.py test_reconciliation_match.py
git commit -m "$(cat <<'EOF'
feat: whole-invoice document text blob for Mode A targets

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: `evaluate_query` — pure scoring function

**Files:**
- Modify: `reconciliation_match_experiment.py`
- Test: `test_reconciliation_match.py`

- [ ] **Step 1: Write the failing test**

Append to `test_reconciliation_match.py`:

```python
from reconciliation_match_experiment import evaluate_query


def test_evaluate_query_hit_at_top1():
    matches = [{"record_id": "a", "score": 0.90},
               {"record_id": "b", "score": 0.50}]
    result = evaluate_query("a", matches, threshold=0.35)
    assert result["hit_top1"] is True
    assert result["hit_top3"] is True


def test_evaluate_query_hit_at_top3_not_top1():
    matches = [{"record_id": "x", "score": 0.90},
               {"record_id": "y", "score": 0.80},
               {"record_id": "a", "score": 0.60}]
    result = evaluate_query("a", matches, threshold=0.35)
    assert result["hit_top1"] is False
    assert result["hit_top3"] is True


def test_evaluate_query_miss():
    matches = [{"record_id": "x", "score": 0.90},
               {"record_id": "y", "score": 0.80}]
    result = evaluate_query("a", matches, threshold=0.35)
    assert result["hit_top1"] is False
    assert result["hit_top3"] is False


def test_evaluate_query_no_match_correct_when_below_threshold():
    matches = [{"record_id": "x", "score": 0.20}]
    result = evaluate_query(None, matches, threshold=0.35)
    assert result["predicted_no_match"] is True
    assert result["hit_top1"] is True
    assert result["hit_top3"] is True


def test_evaluate_query_no_match_wrong_when_above_threshold():
    matches = [{"record_id": "x", "score": 0.80}]
    result = evaluate_query(None, matches, threshold=0.35)
    assert result["predicted_no_match"] is False
    assert result["hit_top1"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest test_reconciliation_match.py -v`
Expected: FAIL — `ImportError: cannot import name 'evaluate_query'`

- [ ] **Step 3: Write minimal implementation**

Append to `reconciliation_match_experiment.py` (after `invoice_to_document_text`).
First, add the module-level constant near the top of the file, immediately
after the closing `"""` of the module docstring:

```python
# Best-similarity below this is reported as "no match". Placeholder value —
# tune after the first run by inspecting the printed scores.
NO_MATCH_THRESHOLD = 0.35
```

Then append the function:

```python
def evaluate_query(expected_id, ranked_matches, threshold=NO_MATCH_THRESHOLD):
    """Score one query's retrieved matches against its ground-truth answer.

    `ranked_matches` is a list of {"record_id", "score"} dicts, best first.
    If the best score is below `threshold` the prediction is "no match".
    For a query whose `expected_id` is None, predicting no-match is correct.
    Returns a dict with `hit_top1`, `hit_top3`, and `predicted_no_match`.
    """
    best_score = ranked_matches[0]["score"] if ranked_matches else 0.0
    predicted_no_match = best_score < threshold
    top1_ids = [m["record_id"] for m in ranked_matches[:1]]
    top3_ids = [m["record_id"] for m in ranked_matches[:3]]

    if expected_id is None:
        return {
            "hit_top1": predicted_no_match,
            "hit_top3": predicted_no_match,
            "predicted_no_match": predicted_no_match,
        }
    return {
        "hit_top1": (not predicted_no_match) and expected_id in top1_ids,
        "hit_top3": (not predicted_no_match) and expected_id in top3_ids,
        "predicted_no_match": predicted_no_match,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest test_reconciliation_match.py -v`
Expected: PASS — 15 tests pass.

- [ ] **Step 5: Commit**

```bash
git add reconciliation_match_experiment.py test_reconciliation_match.py
git commit -m "$(cat <<'EOF'
feat: pure hit/miss scoring with no-match threshold

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Indexing, retrieval, and the runner

**Files:**
- Modify: `reconciliation_match_experiment.py`

This task adds the ChromaDB-backed code and the runner. It calls the OpenAI
API, so there is no unit test — verification is an import check, the existing
unit tests still passing, and an optional real run.

- [ ] **Step 1: Add imports**

At the top of `reconciliation_match_experiment.py`, immediately after the
module docstring and before the `NO_MATCH_THRESHOLD` constant, add:

```python
import hashlib

import chromadb

from embedding_match_experiment import get_embeddings, EMBEDDING_MODEL

# ChromaDB persists embeddings here so re-runs do not re-call the OpenAI API.
CHROMA_DIR = "./chroma_db"
```

- [ ] **Step 2: Add indexing, retrieval, and runner functions**

Append to the end of `reconciliation_match_experiment.py`:

```python
def _text_hash(text):
    """Stable hash of embedding text + model, used to cache-invalidate Chroma."""
    return hashlib.sha256(
        f"{EMBEDDING_MODEL}\n{text}".encode("utf-8")
    ).hexdigest()


def _summary(record):
    """Short human-readable label for printing a record."""
    parts = []
    for key in ("merchant", "vendor_name", "description"):
        if record.get(key):
            parts.append(str(record[key]))
            break
    for key in ("amount", "total_amount"):
        if record.get(key) not in (None, ""):
            parts.append(f"{record[key]} {record.get('currency', '')}".strip())
            break
    return " | ".join(parts) if parts else record["record_id"]


def build_index(entries, collection_name):
    """Embed entries and persist them to a ChromaDB collection (cosine space).

    `entries` is a list of {"record_id", "text", "metadata"} dicts. Records
    already stored with a matching text+model hash are reused (no API call),
    so re-runs are free unless a record's text or the model changed.
    """
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    existing = collection.get()
    existing_hash = {
        rid: (md or {}).get("text_hash")
        for rid, md in zip(existing["ids"], existing["metadatas"] or [])
    }

    ids, texts, metadatas = [], [], []
    for entry in entries:
        text = entry["text"]
        text_hash = _text_hash(text)
        if existing_hash.get(entry["record_id"]) == text_hash:
            continue  # already embedded with current text + model
        meta = dict(entry["metadata"])
        meta["text_hash"] = text_hash
        ids.append(entry["record_id"])
        texts.append(text)
        metadatas.append(meta)

    if ids:
        embeddings = get_embeddings(texts)
        collection.upsert(
            ids=ids, embeddings=embeddings,
            documents=texts, metadatas=metadatas,
        )
        print(f"[{collection_name}] embedded {len(ids)} new/changed record(s); "
              f"{len(entries) - len(ids)} reused from cache.")
    else:
        print(f"[{collection_name}] all {len(entries)} records reused from cache.")
    return collection


def find_matches(collection, query_record_id, top_k=5):
    """Return the top-k target records most similar to a query record.

    Retrieval is embeddings-only cosine similarity. The `where` filter keeps
    only role=target records, so a query never matches itself or another query.
    similarity_score is reported as (1 - cosine_distance).
    """
    src = collection.get(ids=[query_record_id], include=["embeddings"])
    if not src["ids"]:
        raise ValueError(f"Query record '{query_record_id}' not in index.")
    embedding = src["embeddings"][0]

    result = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        where={"role": "target"},
    )

    matches = []
    for rid, distance, meta in zip(
        result["ids"][0], result["distances"][0], result["metadatas"][0]
    ):
        matches.append({
            "record_id": rid,
            "score": round(1 - distance, 4),
            "summary": meta.get("summary", ""),
        })
    return matches


def run_mode(mode_label, dataset, expected_key, collection_name):
    """Index one mode's records, run every query, print results and hit rates.

    Queries and targets share one collection, tagged by a `role` metadata
    field. Invoice targets (those with `line_items`) are embedded as a whole-
    document blob; everything else is embedded as a field-labeled line record.
    """
    queries = dataset["queries"]
    targets = dataset["targets"]

    entries = []
    for q in queries:
        entries.append({
            "record_id": q["record_id"],
            "text": record_to_text(q),
            "metadata": {"role": "query", "summary": _summary(q)},
        })
    for t in targets:
        text = invoice_to_document_text(t) if "line_items" in t else record_to_text(t)
        entries.append({
            "record_id": t["record_id"],
            "text": text,
            "metadata": {"role": "target", "summary": _summary(t)},
        })

    collection = build_index(entries, collection_name)

    print("\n" + "=" * 72)
    print(mode_label)
    print("=" * 72)

    hits_top1 = hits_top3 = 0
    for q in queries:
        matches = find_matches(collection, q["record_id"], top_k=5)
        expected_id = q[expected_key]
        verdict = evaluate_query(expected_id, matches)
        hits_top1 += int(verdict["hit_top1"])
        hits_top3 += int(verdict["hit_top3"])

        status = "HIT " if verdict["hit_top1"] else (
            "top3" if verdict["hit_top3"] else "MISS")
        print(f"\n[{status}] {q['record_id']}: {_summary(q)}")
        print(f"  expected: {expected_id}")
        if verdict["predicted_no_match"]:
            print(f"  predicted: NO MATCH (best score below {NO_MATCH_THRESHOLD})")
        for rank, m in enumerate(matches, start=1):
            mark = "  <-- expected" if m["record_id"] == expected_id else ""
            print(f"  {rank}. {m['score']:.4f}  {m['record_id']}  "
                  f"{m['summary']}{mark}")

    n = len(queries)
    print(f"\n--- {mode_label} summary ---")
    print(f"  top-1 hit rate: {hits_top1}/{n} ({hits_top1 / n:.0%})")
    print(f"  top-3 hit rate: {hits_top3}/{n} ({hits_top3 / n:.0%})")


def run():
    """Run both matching modes and print accuracy summaries."""
    print(f"Model: {EMBEDDING_MODEL}  |  Retrieval: cosine similarity only")
    print("Embeddings-only: no amount / invoice-number / date / vendor scoring.")
    print(f"No-match threshold: {NO_MATCH_THRESHOLD}")

    run_mode(
        "MODE A — credit card line  ->  whole invoice document",
        create_mode_a_dataset(), "expected_invoice_id", "reconciliation",
    )
    run_mode(
        "MODE B — delivery order line  ->  invoice line",
        create_mode_b_dataset(), "expected_invoice_line_id", "line_matching",
    )


if __name__ == "__main__":
    run()
```

- [ ] **Step 3: Verify the module imports and existing tests still pass**

Run: `python -c "import reconciliation_match_experiment"`
Expected: no output, exit code 0 (no API call happens at import time).

Run: `pytest test_reconciliation_match.py -v`
Expected: PASS — 15 tests still pass.

- [ ] **Step 4: Optional real run (requires `OPENAI_API_KEY` in `.env`)**

Run: `python reconciliation_match_experiment.py`
Expected: prints Mode A and Mode B blocks, each query with its top-5 matches
and a HIT/top3/MISS status, then top-1 and top-3 hit-rate summaries. If no API
key is configured the script exits with the same clear error as the existing
experiment — that is acceptable; skip this step if so.

- [ ] **Step 5: Commit**

```bash
git add reconciliation_match_experiment.py
git commit -m "$(cat <<'EOF'
feat: ChromaDB indexing, retrieval, and two-mode scoring runner

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: README section

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add a section to `README.md`**

Append to the end of `README.md`:

```markdown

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
```

- [ ] **Step 2: Verify**

Run: `cat README.md`
Expected: the new section appears at the end, well-formed.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "$(cat <<'EOF'
docs: README section for reconciliation & line-matching experiment

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Self-Review Notes

- **Spec coverage:** Mode A dataset (Task 1), Mode B dataset (Task 2), `record_to_text` (Task 3), `invoice_to_document_text` (Task 4), `evaluate_query` + `NO_MATCH_THRESHOLD` (Task 5), `build_index` / `find_matches` / two collections / `run_mode` / `run` (Task 6), tests (Tasks 1-5), README (Task 7), reuse of `get_embeddings` (Task 6). All hard cases from the spec are present in the Task 1 and Task 2 datasets (cryptic merchant code, partial payment, same-amount distractor, FX pair, no-match fee; near-duplicates, OCR/abbreviation, rewording, quantity mismatch).
- **Type consistency:** `find_matches` returns dicts with keys `record_id` / `score` / `summary`; `evaluate_query` reads `record_id` and `score`; `run_mode` reads all three — consistent. Datasets return `{"queries", "targets"}`; `run_mode` reads both — consistent. `expected_invoice_id` (Mode A) and `expected_invoice_line_id` (Mode B) are passed via the `expected_key` argument — consistent.
- **No placeholders:** every step contains complete code or an exact command. `NO_MATCH_THRESHOLD = 0.35` is an intentional, documented tunable constant, not a plan gap.

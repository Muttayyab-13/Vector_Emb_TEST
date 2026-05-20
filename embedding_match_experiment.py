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

import chromadb
from openai import OpenAI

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

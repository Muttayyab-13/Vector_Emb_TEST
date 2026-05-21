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

import hashlib

import chromadb

from embedding_match_experiment import get_embeddings, EMBEDDING_MODEL

# ChromaDB persists embeddings here so re-runs do not re-call the OpenAI API.
CHROMA_DIR = "./chroma_db"

# Best-similarity below this is reported as "no match". Placeholder value —
# tune after the first run by inspecting the printed scores.
NO_MATCH_THRESHOLD = 0.35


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
         "quantity": 8, "unit": "pcs",  # quantity mismatch vs inv_line_004 — deliberate stress case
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


def _indent(text, prefix="      "):
    """Indent every line of a (possibly multi-line) string for nested printing."""
    return "\n".join(prefix + line for line in text.splitlines())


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
    similarity_score is reported as (1 - cosine_distance). Each match carries
    its full embedding `text` so the caller can print what was matched.
    """
    src = collection.get(ids=[query_record_id], include=["embeddings"])
    if not src["ids"]:
        raise ValueError(f"Query record '{query_record_id}' not in index.")
    embedding = src["embeddings"][0]

    result = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        where={"role": "target"},
        include=["documents", "distances", "metadatas"],
    )

    matches = []
    for rid, distance, document, meta in zip(
        result["ids"][0], result["distances"][0],
        result["documents"][0], result["metadatas"][0],
    ):
        matches.append({
            "record_id": rid,
            "score": round(1 - distance, 4),
            "summary": meta.get("summary", ""),
            "text": document,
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

        if verdict["hit_top1"]:
            status = "HIT — expected match retrieved at rank 1"
        elif verdict["hit_top3"]:
            status = "PARTIAL — expected match retrieved within top 3"
        else:
            status = "MISS — expected match not in top 3"

        print("\n" + "-" * 72)
        print(f"QUERY  {q['record_id']}   [{status}]")
        print("\n  INPUT RECORD (what we are matching FROM):")
        print(_indent(record_to_text(q)))
        if expected_id is None:
            print("\n  EXPECTED MATCH: none — this line is not expected to "
                  "match any record")
        else:
            print(f"\n  EXPECTED MATCH: {expected_id}")
        if verdict["predicted_no_match"]:
            print(f"  PREDICTION: no match (best similarity below "
                  f"NO_MATCH_THRESHOLD = {NO_MATCH_THRESHOLD})")

        print(f"\n  TOP {len(matches)} RETRIEVED MATCHES (what we matched TO):")
        for rank, m in enumerate(matches, start=1):
            mark = "   <== EXPECTED MATCH" if m["record_id"] == expected_id else ""
            print(f"\n    #{rank}  similarity {m['score']:.4f}  "
                  f"record {m['record_id']}{mark}")
            print(_indent(m["text"], prefix="        "))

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

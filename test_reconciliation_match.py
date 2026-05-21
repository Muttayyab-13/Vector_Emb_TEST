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


def test_evaluate_query_real_id_suppressed_by_threshold():
    # Expected id IS in the ranked matches, but its score is below threshold,
    # so the prediction is "no match" and neither hit credit is given.
    matches = [{"record_id": "a", "score": 0.25},
               {"record_id": "b", "score": 0.10}]
    result = evaluate_query("a", matches, threshold=0.35)
    assert result["predicted_no_match"] is True
    assert result["hit_top1"] is False
    assert result["hit_top3"] is False

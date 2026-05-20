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

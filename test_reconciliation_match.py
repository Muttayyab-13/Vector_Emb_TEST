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

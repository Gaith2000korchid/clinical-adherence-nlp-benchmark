"""Tests unitaires des extracteurs."""

def test_rules_basic():
    from adherence_extraction.rules_extractor import extract_with_rules
    result = extract_with_rules("test")
    assert isinstance(result, list)

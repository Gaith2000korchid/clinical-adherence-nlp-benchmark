"""Validation des corpus externes (schéma 2.1)."""

import copy
import json

import pytest

import generate_synthetic_data as gen
from adherence_extraction.corpus import CorpusError, load_corpus, validate_corpus

TEXT = "Rx : ramipril 5 mg 1x/j."


def valid_corpus():
    return {"schema_version": "2.1", "synthetic": False, "n_documents": 1, "documents": [{
        "id": "ext_001", "text": TEXT,
        "annotations": [{"type": "Prescription", "medication": "ramipril", "dose": "5 mg",
                         "quantity": None, "frequency": "1x/j", "duration": None, "negated": False,
                         "evidence": {"start": 0, "end": len(TEXT), "text": TEXT},
                         "medication_span": {"start": 5, "end": 13}}]}]}


def test_valid_external_corpus():
    assert validate_corpus(valid_corpus()) == []


def test_generated_corpus_valid():
    assert validate_corpus(gen.generate_corpus(30, 11)) == []


def mutate(fn):
    c = copy.deepcopy(valid_corpus())
    fn(c)
    return validate_corpus(c)


def ann(c):
    return c["documents"][0]["annotations"][0]


@pytest.mark.parametrize("fn,fragment", [
    (lambda c: ann(c).update(type="Autre"), "type inconnu"),
    (lambda c: ann(c).pop("duration"), "champs manquants"),
    (lambda c: ann(c).update(posology="5 mg 1x/j"), "non autorisés"),
    (lambda c: ann(c).update(adherence="bonne"), "non autorisés"),
    (lambda c: ann(c).update(dose="10 mg"), "absent de la phrase"),
    (lambda c: ann(c).update(negated=None), "booléen"),
    (lambda c: ann(c).update(medication=""), "chaîne non vide"),
    (lambda c: ann(c)["evidence"].update(end=999), "hors de"),
    (lambda c: ann(c)["evidence"].update(text="autre"), "ne correspond pas"),
    (lambda c: ann(c)["medication_span"].update(start=0, end=4), "ne désigne pas"),
    (lambda c: c["documents"].append(copy.deepcopy(c["documents"][0])), "id dupliqué"),
    (lambda c: c.update(n_documents=5), "n_documents"),
    (lambda c: c.update(synthetic="oui"), "synthetic"),
    (lambda c: c.update(schema_version="3.0"), "non pris en charge"),
    (lambda c: c.pop("documents"), "documents"),
])
def test_invalid_corpora_detected(fn, fragment):
    errors = mutate(fn)
    assert any(fragment in e for e in errors), errors


def test_categorical_values_checked():
    c = gen.generate_corpus(40, 5)
    prise = next(a for d in c["documents"] for a in d["annotations"] if a["type"] == "Prise")
    prise["regimen_basis"] = "habituel"
    assert any("regimen_basis" in e for e in validate_corpus(c))


def test_load_corpus_errors(tmp_path):
    with pytest.raises(CorpusError, match="introuvable"):
        load_corpus(tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{pas du json", encoding="utf-8")
    with pytest.raises(CorpusError, match="illisible"):
        load_corpus(bad)
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps({"schema_version": "2.1", "documents": [{"id": 1}]}), encoding="utf-8")
    with pytest.raises(CorpusError, match="invalide"):
        load_corpus(inv)


def test_validate_cli(tmp_path):
    import validate_corpus as cli
    good = tmp_path / "good.json"
    good.write_text(json.dumps(valid_corpus()), encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    assert cli.main([str(good)]) == 0
    assert cli.main([str(good), str(bad)]) == 1

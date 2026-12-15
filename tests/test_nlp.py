"""Extracteur spaCy : ignoré proprement si spaCy ou le modèle français est indisponible.

Exception : avec ``REQUIRE_SPACY=1`` (job NLP de la CI), l'indisponibilité de
spaCy ou du modèle français est une ERREUR, pas un test ignoré.
"""

import os

import pytest

from adherence_extraction import nlp_extractor as nlp_mod

ok, reason = nlp_mod.check_spacy()
REQUIRE_SPACY = os.environ.get("REQUIRE_SPACY") == "1"
if REQUIRE_SPACY and not ok:
    raise RuntimeError(f"REQUIRE_SPACY=1 mais spaCy est indisponible : {reason}")
needs_spacy = pytest.mark.skipif(not ok, reason=f"spaCy indisponible : {reason}")


@pytest.mark.skipif(not REQUIRE_SPACY, reason="contrôle réservé au job NLP (REQUIRE_SPACY=1)")
def test_required_spacy_model_is_loaded():
    assert ok, reason
    nlp = nlp_mod.get_nlp()
    assert nlp is not None and nlp.lang == "fr"
    assert nlp.meta.get("name") in ("core_news_sm", "core_news_md")


def test_empty_text_without_model():
    assert nlp_mod.extract_with_nlp("") == []


@needs_spacy
def test_schema_v2():
    evs = nlp_mod.extract_with_nlp("Rx : ramipril 5 mg 1x/j.")
    assert len(evs) == 1
    e = evs[0]
    assert e["type"] == "Prescription" and e["dose"] == "5 mg" and e["frequency"] == "1x/j"
    assert "posology" not in e and set(nlp_mod.TYPE_FIELDS["Prescription"]) <= set(e)


@needs_spacy
def test_multiple_doses():
    evs = nlp_mod.extract_with_nlp("Traitement habituel : ramipril 5 mg 1x/j et metformine 850 mg 2x/j.")
    by_med = {e["medication"]: e for e in evs}
    assert by_med["ramipril"]["dose"] == "5 mg" and by_med["metformine"]["dose"] == "850 mg"


@needs_spacy
def test_quantity_and_date_not_frequency():
    e = nlp_mod.extract_with_nlp("A pris 2 cp de ramipril 5 mg ce matin.")[0]
    assert e["quantity"] == "2 cp" and e["dose"] == "5 mg" and e["frequency"] is None


@needs_spacy
def test_negation():
    e = nlp_mod.extract_with_nlp("Pas de prescription d'apixaban ce jour.")[0]
    assert e["negated"] is True


@needs_spacy
def test_hypothetical_ignored():
    assert nlp_mod.extract_with_nlp("Discuter l'introduction du tramadol si persistance des symptômes.") == []


@needs_spacy
def test_no_inferred_adherence():
    e = nlp_mod.extract_with_nlp("Traitement habituel : ramipril 5 mg 1x/j.")[0]
    assert e.get("adherence") is None


# ---- Régressions des arbitrages 2.1 (extracteur spaCy)

@needs_spacy
@pytest.mark.parametrize("text", [
    "La patiente refuse de prendre le ramipril prescrit.",
    "A oublié sa prise de ramipril hier.",
])
def test_patient_refusal_and_omission_negated(text):
    evs = nlp_mod.extract_with_nlp(text)
    assert [(e["type"], e["negated"]) for e in evs] == [("Prise", True)]


@needs_spacy
@pytest.mark.parametrize("text", [
    "Un traitement par apixaban a été proposé, refusé par le patient.",
    "Introduction du tramadol proposée, refusée par la patiente.",
])
def test_refused_proposal_not_extracted(text):
    assert not any(e["type"] == "Prescription" for e in nlp_mod.extract_with_nlp(text))


@needs_spacy
@pytest.mark.parametrize("text,expected", [
    ("Oublis fréquents de metformine (environ 2 prises manquées par semaine), 850 mg 2x/j en théorie.",
     "prescribed"),
    ("A pris 2 cp de ramipril 5 mg hier.", "reported_actual"),
    ("Traitement habituel : ramipril 5 mg 1x/j.", None),
])
def test_regimen_basis(text, expected):
    e = nlp_mod.extract_with_nlp(text)[0]
    assert e["regimen_basis"] == expected


# Arbitrage 3 (clôture phase 1) : prise irrégulière et regimen_basis
@needs_spacy
@pytest.mark.parametrize("text,expected", [
    ("Prend ramipril 5 mg 1x/j de façon irrégulière.", None),
    ("A pris 2 cp de ramipril 5 mg hier malgré des oublis fréquents.", "reported_actual"),
])
def test_irregular_intake_regimen_basis(text, expected):
    evs = [e for e in nlp_mod.extract_with_nlp(text) if e["type"] == "Prise"]
    assert len(evs) == 1 and evs[0]["regimen_basis"] == expected

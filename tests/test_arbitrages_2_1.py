"""Tests de régression des arbitrages méthodologiques du schéma 2.1.

Chaque section correspond à un arbitrage (docs/annotation_guidelines.md,
« Historique des versions »). Les cas vérifient de façon cohérente le
générateur (annotations de référence), l'extracteur par règles, l'extracteur
LLM (prompt, schéma, normalisation) et l'évaluation.
"""

import random
import subprocess
from pathlib import Path

import pytest

import generate_synthetic_data as gen
from adherence_extraction import llm_extractor as llm
from adherence_extraction.corpus import validate_corpus
from adherence_extraction.evaluation import MODE_FIELDS, attribute_agreement, evaluate_all
from adherence_extraction.rules_extractor import extract_with_rules

ROOT = Path(__file__).resolve().parent.parent
MED = {m["name"]: m for m in gen.MEDICATIONS}
PAT = gen.PATIENTS[0]


def generated(maker, med, prefix, tries=4000, seed=0):
    """Phrases produites par ``maker`` commençant par ``prefix`` (avec annotations)."""
    rng = random.Random(seed)
    out = []
    for _ in range(tries):
        s, anns = maker(rng, MED[med], PAT)
        if s.startswith(prefix) or prefix in s:
            out.append((s, anns))
    assert out, f"gabarit introuvable : {prefix}"
    return out


def one_rule(text, ev_type):
    evs = [e for e in extract_with_rules(text) if e["type"] == ev_type]
    assert len(evs) == 1, evs
    return evs[0]


@pytest.fixture(scope="module")
def corpus():
    return gen.generate_corpus(400, 2024)


def anns(corpus, pred=lambda a: True):
    return [(d, a) for d in corpus["documents"] for a in d["annotations"] if pred(a)]


# 1. Fenêtre thérapeutique : initiative null si le décideur n'est pas explicite
def test_a1_therapeutic_window_initiative_null(corpus):
    found = anns(corpus, lambda a: a["evidence"]["text"].startswith("Fenêtre thérapeutique"))
    assert found and all(a["initiative"] is None for _, a in found)
    e = one_rule("Fenêtre thérapeutique du ramipril le 12/03 pour hypotension orthostatique.", "Interruption")
    assert e["initiative"] is None


# 2. Observance : non-prise ≠ non-observance
@pytest.mark.parametrize("text,expected", [
    ("N'a jamais pris le ramipril 5 mg malgré l'ordonnance.", "nulle"),
    ("Le patient ne prend pas son traitement par ramipril depuis 2 ans.", "nulle"),
    ("Le patient dit ne plus prendre le ramipril le matin.", None),      # pas de prescription établie
    ("A oublié sa prise de ramipril hier.", None),                       # omission ponctuelle
    ("Le patient refuse de prendre le ramipril prescrit.", None),         # aucune période documentée
])
def test_a2_rules_negated_intake_adherence(text, expected):
    e = one_rule(text, "Prise")
    assert e["negated"] is True
    assert e["adherence"] == expected


def test_a2_generator_nulle_only_for_documented_complete_absence(corpus):
    for _, a in anns(corpus, lambda a: a["type"] == "Prise" and a["negated"]):
        text = a["evidence"]["text"]
        if a["adherence"] == "nulle":
            assert ("jamais" in text and "ordonnance" in text) or ("son traitement" in text and "depuis" in text)
        else:
            assert a["adherence"] is None
    neg = anns(corpus, lambda a: a["type"] == "Prise" and a["negated"])
    assert any(a["adherence"] is None for _, a in neg) and any(a["adherence"] == "nulle" for _, a in neg)


def test_a2_omission_is_negated_intake_with_date():
    for s, (a,) in generated(gen.make_prise, "ramipril", "A oublié"):
        assert a["type"] == "Prise" and a["negated"] is True and a["date"] and a["adherence"] is None


# 3. Initiative du patient : décision personnelle explicite seulement
@pytest.mark.parametrize("text,expected", [
    ("A arrêté de lui-même le ramipril hier, motif non précisé.", "patient"),
    ("Arrêt du ramipril hier à l'initiative du patient pour toux sèche.", "patient"),
    ("Arrêt du ramipril hier pour décision du patient.", "patient"),
    ("Le patient a interrompu le ramipril hier (toux sèche).", None),
    ("Arrêt du ramipril hier pour oubli.", None),
    ("Arrêt du ramipril hier pour coût du traitement.", None),
    ("Arrêt du ramipril hier pour voyage à l'étranger.", None),
    ("Arrêt du ramipril hier pour rupture de stock en pharmacie.", None),
    ("Arrêt de l'insuline glargine hier pour refus des injections.", None),
    ("Arrêt de l'insuline glargine hier pour refus des injections par le patient.", "patient"),
])
def test_a3_rules_patient_initiative(text, expected):
    assert one_rule(text, "Interruption")["initiative"] == expected


def test_a3_generator_patient_initiative_is_explicit(corpus):
    cues = ("de lui-même", "d'elle-même", "initiative du patient", "décision du patient",
            "refus des injections par le patient")
    for _, a in anns(corpus, lambda a: a["type"] == "Interruption"):
        text = a["evidence"]["text"]
        if a["initiative"] == "patient":
            assert any(c in text for c in cues), text
        if "a interrompu" in text and not any(c in text for c in cues):
            assert a["initiative"] is None
        if a["reason"] == "refus des injections":
            assert a["initiative"] is None


# 4. Interruption niée : initiative et motif null
def test_a4_negated_interruption(corpus):
    neg = anns(corpus, lambda a: a["type"] == "Interruption" and a["negated"])
    assert neg and all(a["initiative"] is None and a["reason"] is None for _, a in neg)
    e = one_rule("Pas d'arrêt du ramipril malgré les nausées.", "Interruption")
    assert e["negated"] is True and e["reason"] is None and e["initiative"] is None
    bad = {"schema_version": "2.1", "documents": [{
        "id": "x", "text": "Pas d'arrêt du ramipril malgré nausées.",
        "annotations": [{"type": "Interruption", "medication": "ramipril", "date": None,
                         "reason": "nausées", "initiative": None, "negated": True,
                         "evidence": {"start": 0, "end": 39, "text": "Pas d'arrêt du ramipril malgré nausées."},
                         "medication_span": {"start": 15, "end": 23}}]}]}
    assert any("reason doit être null" in e for e in validate_corpus(bad))


# 5. regimen_basis : prescribed / reported_actual / null, hors des quatre métriques
@pytest.mark.parametrize("text,expected", [
    ("Oublis fréquents de metformine (environ 2 prises manquées par semaine), 850 mg 2x/j en théorie.",
     "prescribed"),
    ("N'a jamais pris le ramipril 5 mg malgré l'ordonnance.", "prescribed"),
    ("A pris 2 cp de ramipril 5 mg hier.", "reported_actual"),
    ("Dernière prise de bisoprolol 5 mg ce matin.", "reported_actual"),
    ("Le patient prend ramipril 5 mg 1x/j depuis 2 ans.", "reported_actual"),
    ("Traitement habituel : ramipril 5 mg 1x/j.", None),
    ("Pt sous ramipril 5 mg 1x/j depuis 2 ans.", None),
    ("Prend ramipril 5 mg 1x/j de façon irrégulière.", None),
    ("Le patient ne prend pas son traitement par ramipril depuis 2 ans.", None),
])
def test_a5_rules_regimen_basis(text, expected):
    assert one_rule(text, "Prise")["regimen_basis"] == expected


def test_a5_forgetting_sentence_keeps_prescribed_values():
    for s, (a,) in generated(gen.make_prise, "metformine", "Oublis fréquents"):
        assert a["dose"] and a["frequency"] and a["regimen_basis"] == "prescribed"


def test_a5_regimen_basis_values_and_scope(corpus):
    for _, a in anns(corpus):
        if a["type"] == "Prise":
            assert a["regimen_basis"] in (None, "prescribed", "reported_actual")
            if not any(a[f] for f in ("dose", "frequency", "quantity")):
                assert a["regimen_basis"] is None
        else:
            assert "regimen_basis" not in a


def test_a5_regimen_basis_not_in_the_four_metrics(corpus):
    assert all("regimen_basis" not in f for m in MODE_FIELDS.values() for f in m.values())
    gold = [d["annotations"] for d in corpus["documents"]]
    flipped = [[{**a, "regimen_basis": None} if a["type"] == "Prise" else a for a in g] for g in gold]
    res = evaluate_all(flipped, gold)
    assert all(r["micro"]["f1"] == 1.0 for r in res.values())
    agr = attribute_agreement(flipped, gold)["regimen_basis"]
    assert agr["accuracy"] < 1.0


def test_a5_llm_schema_and_normalization():
    props = llm.OUTPUT_SCHEMA["properties"]["events"]["items"]["properties"]
    assert set(props["regimen_basis"]["enum"]) == {"prescribed", "reported_actual", None}
    raw = {"type": "Prise", "medication": "ramipril", "regimen_basis": "Prescribed", "negated": False}
    assert llm._normalize_event(raw, "ramipril")["regimen_basis"] == "prescribed"
    raw["regimen_basis"] = "théorique"
    assert llm._normalize_event(raw, "ramipril")["regimen_basis"] is None
    raw["type"] = "Prescription"
    assert "regimen_basis" not in llm._normalize_event(raw, "ramipril")


# 6. Hypothèses et refus
def test_a6_doctor_refusal_is_negated_prescription():
    e = one_rule("Il n'a pas été jugé utile de prescrire tramadol.", "Prescription")
    assert e["negated"] is True


def test_a6_patient_refusal_is_negated_intake():
    evs = extract_with_rules("La patiente refuse de prendre le ramipril prescrit.")
    assert [(e["type"], e["negated"]) for e in evs] == [("Prise", True)]
    for s, (a,) in generated(gen.make_prise, "ramipril", "refuse de prendre"):
        assert a["type"] == "Prise" and a["negated"] is True and a["adherence"] is None


@pytest.mark.parametrize("text", [
    "Un traitement par apixaban a été proposé, refusé par le patient.",
    "Introduction du tramadol proposée, refusée par la patiente.",
    "Discuter l'introduction du tramadol si persistance des symptômes.",
])
def test_a6_proposed_or_hypothetical_not_extracted(text):
    assert extract_with_rules(text) == []


def test_a6_proposals_not_annotated(corpus):
    n = 0
    for d in corpus["documents"]:
        for marker in ("a été proposé", "proposée, refusée"):
            if marker in d["text"]:
                n += 1
                pos = d["text"].index(marker)
                assert not any(a["evidence"]["start"] <= pos < a["evidence"]["end"] for a in d["annotations"])
    assert n > 0


def test_a6_prompt_mentions_refusals():
    p = llm.SYSTEM_PROMPT
    assert "refuse de prendre" in p and "proposé puis refusé" in p and "ne pas prescrire" in p


# 7. Quantité des prescriptions : annotée, exclue du mode extended
def test_a7_prescription_quantity_annotated_not_evaluated():
    assert "quantity" in gen.TYPE_FIELDS["Prescription"]
    assert "quantity" not in MODE_FIELDS["extended"]["Prescription"]
    gold = [{"type": "Prescription", "medication": "x", "negated": False, "dose": "5 mg",
             "frequency": "1x/j", "duration": None, "quantity": "1 cp"}]
    pred = [{**gold[0], "quantity": None}]
    assert evaluate_all(pred, gold)["extended"]["micro"]["f1"] == 1.0


# 8. posology supprimé
def test_a8_no_posology(corpus):
    assert all("posology" not in a for _, a in anns(corpus))
    assert all("posology" not in e for e in extract_with_rules("Rx : ramipril 5 mg 1x/j."))


# 9. Corpus v1 refusé (et 2.0, archivé)
def test_a9_v1_and_v2_0_rejected():
    assert "v1" in validate_corpus([])[0]
    assert "2.0" in validate_corpus({"schema_version": "2.0", "documents": []})[0]


# 10. Corpus générés ignorés ; corpus figés et résultats versionnables
@pytest.mark.parametrize("path,ignored", [
    ("data/raw/synthetic_samples_v2.1.json", True),
    ("data/raw/synthetic_samples_schema2.1_gen2.1.1.json", True),
    ("data/frozen/challenge_v1.json", False),
    ("results/schema_2.1/report.json", False),
])
def test_a10_gitignore(path, ignored):
    r = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    if r.returncode not in (0, 1):
        pytest.skip("git indisponible")
    assert (r.returncode == 0) == ignored


# Cohérence : le prompt LLM reflète les arbitrages 1, 3 et 4
def test_prompt_reflects_arbitrages():
    p = llm.SYSTEM_PROMPT
    assert "fenêtre thérapeutique" in p and "le patient a interrompu" in p
    assert '"reason" et "initiative" valent null' in p
    for _, out in llm.FEW_SHOT:
        for ev in out["events"]:
            if ev["type"] == "Interruption" and ev["negated"]:
                assert ev["reason"] is None and ev["initiative"] is None

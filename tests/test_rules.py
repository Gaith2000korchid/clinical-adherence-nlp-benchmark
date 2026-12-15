"""Extracteur par règles : schéma v2, négations, doses multiples, hypothèses, inférences."""

import pytest

from adherence_extraction.rules_extractor import extract_with_rules, split_sentences

TYPE_FIELDS = {
    "Prescription": {"dose", "quantity", "frequency", "duration"},
    "Prise": {"dose", "quantity", "frequency", "date", "since", "adherence"},
    "Interruption": {"date", "reason", "initiative"},
}


def one(text, ev_type=None):
    evs = [e for e in extract_with_rules(text) if ev_type is None or e["type"] == ev_type]
    assert len(evs) == 1, evs
    return evs[0]


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_empty_documents(text):
    assert extract_with_rules(text) == []


def test_no_event_text():
    assert extract_with_rules("Examen clinique sans particularité. TA 130/80.") == []


def test_schema_v2_without_posology():
    for text in ("Rx : ramipril 5 mg 1x/j x 7j.", "Prend bien son traitement par ramipril 5 mg 1x/j.",
                 "Arrêt du ramipril hier pour toux sèche."):
        e = one(text)
        assert TYPE_FIELDS[e["type"]] <= set(e)
        assert "posology" not in e


def test_quantity_dose_date_distinct():
    e = one("A pris 2 cp de ramipril 5 mg hier.")
    assert (e["type"], e["quantity"], e["dose"], e["date"], e["frequency"]) == \
        ("Prise", "2 cp", "5 mg", "hier", None)
    assert e["adherence"] is None


def test_ce_matin_is_a_date_not_a_frequency():
    e = one("Dernière prise de bisoprolol 5 mg ce matin.")
    assert e["date"] == "ce matin" and e["frequency"] is None


def test_multiple_doses_in_one_sentence():
    evs = extract_with_rules("Traitement habituel : ramipril 5 mg 1x/j et metformine 850 mg 2x/j.")
    by_med = {e["medication"]: e for e in evs}
    assert by_med["ramipril"]["dose"] == "5 mg" and by_med["ramipril"]["frequency"] == "1x/j"
    assert by_med["metformine"]["dose"] == "850 mg" and by_med["metformine"]["frequency"] == "2x/j"


def test_multiple_prescriptions_one_sentence():
    evs = extract_with_rules("Rx : apixaban 5 mg 2x/j ; atorvastatine 40 mg le soir.")
    by_med = {e["medication"]: e for e in evs}
    assert by_med["apixaban"]["dose"] == "5 mg"
    assert by_med["atorvastatine"]["dose"] == "40 mg"
    assert by_med["atorvastatine"]["frequency"] == "le soir"


def test_switch_sentence():
    evs = extract_with_rules("Arrêt du ramipril hier pour toux sèche, relais par amlodipine 5 mg le soir.")
    types = {(e["type"], e["medication"]) for e in evs}
    assert types == {("Interruption", "ramipril"), ("Prescription", "amlodipine")}
    stop = next(e for e in evs if e["type"] == "Interruption")
    assert stop["reason"] == "toux sèche" and stop["initiative"] is None


@pytest.mark.parametrize("text,ev_type", [
    ("Pas de prescription d'apixaban ce jour.", "Prescription"),
    ("Il n'a pas été jugé utile de prescrire tramadol.", "Prescription"),
    ("Le patient ne prend pas son traitement par metformine depuis 2 ans.", "Prise"),
    ("N'a jamais pris le ramipril 5 mg malgré l'ordonnance.", "Prise"),
    ("Poursuite du bisoprolol sans interruption.", "Interruption"),
    ("Pas d'arrêt du Kardégic malgré épistaxis.", "Interruption"),
])
def test_negations(text, ev_type):
    e = one(text, ev_type)
    assert e["negated"] is True


def test_affirmative_not_negated():
    assert one("Mise sous metformine 850 mg 2x/j.")["negated"] is False


def test_negated_stop_has_no_initiative_nor_reason():
    e = one("Pas d'arrêt du Kardégic malgré décision du patient.")
    assert e["negated"] is True and e["initiative"] is None and e["reason"] is None


@pytest.mark.parametrize("text,expected", [
    ("Traitement habituel : ramipril 5 mg 1x/j.", None),
    ("Pt sous ramipril 5 mg 1x/j depuis 2 ans.", None),
    ("Pt reçoit ramipril 5 mg 1x/j depuis 2 ans, bonne tolérance.", None),
    ("Prend bien son traitement par ramipril 5 mg 1x/j.", "bonne"),
    ("Prend ramipril 5 mg 1x/j de façon irrégulière.", "partielle"),
])
def test_adherence_only_when_explicit(text, expected):
    assert one(text, "Prise")["adherence"] == expected


@pytest.mark.parametrize("text,expected", [
    ("Arrêt du ramipril hier pour hyperkaliémie.", None),
    ("Arrêt du ramipril hier pour oubli.", None),
    ("Arrêt du ramipril hier pour coût du traitement.", None),
    ("Le patient a interrompu le ramipril hier (toux sèche).", None),
    ("Le patient a interrompu le ramipril hier (décision du patient).", "patient"),
    ("A arrêté de lui-même le ramipril hier, motif non précisé.", "patient"),
    ("Nous arrêtons le ramipril ce jour en raison de : toux sèche.", "médecin"),
])
def test_initiative_only_when_explicit(text, expected):
    assert one(text, "Interruption")["initiative"] == expected


@pytest.mark.parametrize("text", [
    "Discuter l'introduction du tramadol si persistance des symptômes.",
    "Un relais par apixaban pourra être envisagé en cas de récidive.",
    "Introduction de l'atorvastatine à discuter lors de la prochaine consultation.",
])
def test_hypothetical_events_ignored(text):
    assert extract_with_rules(text) == []


def test_positions_valid():
    text = "Patient de 60 ans. Rx : ramipril 5 mg 1x/j. Arrêt du Kardégic hier pour épistaxis."
    for e in extract_with_rules(text):
        ev = e["evidence"]
        assert text[ev["start"]:ev["end"]] == ev["text"]
        m = e["medication_span"]
        assert text[m["start"]:m["end"]] == e["medication"]


def test_split_sentences_offsets():
    text = "Phrase un. M. X prend ramipril. Fin."
    for s in split_sentences(text):
        assert text[s.start:s.end] == s.text

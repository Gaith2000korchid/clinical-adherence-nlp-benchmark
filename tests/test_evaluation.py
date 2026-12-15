"""Évaluation : quatre modes, appariement un à un, doublons, conventions de calcul."""

import copy

import pytest

import generate_synthetic_data as gen
from adherence_extraction.evaluation import (
    MODE_FIELDS, MODES, evaluate, evaluate_all, event_key, match_document, normalize_value,
)


def ev(t, med, negated=False, **kw):
    return {"type": t, "medication": med, "negated": negated, **kw}


GOLD = [
    ev("Prescription", "ramipril", dose="5 mg", frequency="1x/j", duration="x 7j"),
    ev("Prise", "metformine", dose="850 mg", frequency="2x/j", since="depuis 2 ans", adherence="bonne"),
    ev("Interruption", "apixaban", date="hier", reason="hématurie", initiative=None),
]


def test_perfect_all_modes():
    for mode in MODES:
        r = evaluate(copy.deepcopy(GOLD), GOLD, mode)
        assert r["micro"]["f1"] == 1.0 and r["macro"]["f1"] == 1.0
        assert r["overall"] == r["micro"]


def test_order_independence():
    for mode in MODES:
        assert evaluate(list(reversed(GOLD)), GOLD, mode)["micro"] == evaluate(GOLD, GOLD, mode)["micro"]


def test_mode_hierarchy_on_attribute_errors():
    pred = copy.deepcopy(GOLD)
    pred[0]["duration"] = "x 10j"        # extended seulement
    pred[1]["dose"] = "1000 mg"           # strict
    pred[2]["negated"] = True             # polarity
    r = evaluate_all(pred, GOLD)
    assert r["relaxed"]["counts"]["tp"] == 3
    assert r["polarity"]["counts"]["tp"] == 2
    assert r["strict"]["counts"]["tp"] == 1
    assert r["extended"]["counts"]["tp"] == 0


def test_strict_ignores_interruption_attributes_but_extended_checks_them():
    pred = copy.deepcopy(GOLD)
    pred[2]["reason"] = "autre"
    r = evaluate_all(pred, GOLD)
    assert r["strict"]["by_type"]["Interruption"]["tp"] == 1
    assert r["extended"]["by_type"]["Interruption"]["tp"] == 0


def test_mode_fields_spec():
    assert MODE_FIELDS["relaxed"]["Prise"] == ()
    assert MODE_FIELDS["strict"]["Prescription"] == ("negated", "dose", "frequency")
    assert MODE_FIELDS["strict"]["Interruption"] == ("negated",)
    assert set(MODE_FIELDS["extended"]["Prise"]) == {"negated", "dose", "frequency", "quantity",
                                                     "date", "since", "adherence"}
    assert set(MODE_FIELDS["extended"]["Prescription"]) == {"negated", "dose", "frequency", "duration"}
    assert set(MODE_FIELDS["extended"]["Interruption"]) == {"negated", "date", "reason", "initiative"}


def test_duplicates_one_to_one():
    gold = [ev("Prise", "ramipril")]
    pred = [ev("Prise", "ramipril"), ev("Prise", "Ramipril")]
    r = evaluate(pred, gold)
    assert (r["counts"]["tp"], r["counts"]["fp"], r["counts"]["fn"]) == (1, 1, 0)
    # doublons côté référence
    r = evaluate([ev("Prise", "ramipril")], [ev("Prise", "ramipril")] * 2)
    assert (r["counts"]["tp"], r["counts"]["fn"]) == (1, 1)


def test_matching_is_per_document():
    pred = [[ev("Prise", "ramipril")], []]
    gold = [[], [ev("Prise", "ramipril")]]
    r = evaluate(pred, gold)
    assert (r["counts"]["tp"], r["counts"]["fp"], r["counts"]["fn"]) == (0, 1, 1)


def test_negation_none_differs_from_false():
    gold = [ev("Prise", "x", negated=False)]
    assert evaluate([ev("Prise", "x", negated=None)], gold, "polarity")["micro"]["f1"] == 0.0
    assert evaluate([ev("Prise", "x", negated=None)], gold, "relaxed")["micro"]["f1"] == 1.0


def test_absent_event_and_unexpected_event():
    r = evaluate([], GOLD)
    assert r["micro"]["recall"] == 0.0 and r["micro"]["precision"] == 0.0 and r["micro"]["f1"] == 0.0
    r = evaluate(GOLD, [])
    assert r["micro"]["precision"] == 0.0


def test_empty_documents():
    r = evaluate([[], []], [[], []])
    assert r["micro"]["f1"] is None and r["macro"]["f1"] is None
    assert r["counts"]["n_documents"] == 2
    assert all(m["f1"] is None for m in r["by_type"].values())


def test_macro_excludes_absent_classes():
    gold = [ev("Prise", "a"), ev("Prise", "b")]
    pred = [ev("Prise", "a")]
    r = evaluate(pred, gold)
    assert r["by_type"]["Prescription"]["f1"] is None
    assert r["macro"]["classes"] == ["Prise"]
    assert r["macro"]["f1"] == pytest.approx(r["by_type"]["Prise"]["f1"])
    # une classe présente seulement en prédiction compte (F1 = 0)
    r = evaluate(pred + [ev("Interruption", "z")], gold)
    assert set(r["macro"]["classes"]) == {"Prise", "Interruption"}
    assert r["by_type"]["Interruption"]["f1"] == 0.0


def test_micro_vs_macro_and_support():
    gold = [ev("Prise", m) for m in "abcd"] + [ev("Interruption", "z")]
    pred = [ev("Prise", m) for m in "abcd"]
    r = evaluate(pred, gold)
    assert r["by_type"]["Prise"]["support"] == 4 and r["by_type"]["Interruption"]["support"] == 1
    assert r["micro"]["recall"] == pytest.approx(0.8)
    assert r["macro"]["recall"] == pytest.approx(0.5)


def test_value_normalization():
    assert normalize_value("5 mg") == normalize_value("5mg") == normalize_value(" 5 MG ")
    assert normalize_value("2,5 mg") == normalize_value("2.5mg")
    assert normalize_value("d’hier") == normalize_value("d'hier")
    assert normalize_value("2x/j") != normalize_value("2 fois par jour")
    assert normalize_value("") is None and normalize_value(None) is None
    assert normalize_value(False) is False


def test_errors():
    with pytest.raises(ValueError):
        evaluate([[]], [[], []])
    with pytest.raises(ValueError):
        evaluate([], [], mode="lenient")
    with pytest.raises(ValueError):
        event_key({"type": "Prise"}, "nope")


def test_match_document_counts():
    c = match_document([ev("Prise", "a"), ev("Prise", "b")], [ev("Prise", "a")])
    assert c["Prise"] == {"tp": 1, "fp": 1, "fn": 0}


def test_inverting_all_negations_on_corpus():
    """Inverser toutes les négations : F1 polarity = 0, F1 relaxed inchangée."""
    docs = gen.generate_samples(120, 42)
    gold = [d["annotations"] for d in docs]
    flipped = [[{**a, "negated": not a["negated"]} for a in g] for g in gold]
    before, after = evaluate_all(gold, gold), evaluate_all(flipped, gold)
    assert after["relaxed"]["micro"]["f1"] == before["relaxed"]["micro"]["f1"] == 1.0
    assert after["polarity"]["micro"]["f1"] == 0.0
    assert after["strict"]["micro"]["f1"] == 0.0 and after["extended"]["micro"]["f1"] == 0.0

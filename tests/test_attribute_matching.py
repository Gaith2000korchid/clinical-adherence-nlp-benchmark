"""Appariement des attributs hors modes (evaluation 1.1.0) : déterminisme et
indépendance vis-à-vis de l'ordre des listes.

Le cas de référence reproduit synth_v2_s42_0027 : une Prise de référence et
deux Prises prédites du même médicament, dont une seule a son ``evidence``
dans la phrase de la référence.
"""

import itertools
import json
import random
from pathlib import Path

import pytest

from adherence_extraction.evaluation import (
    EVALUATOR_VERSION, _pair_cost, attribute_agreement, evaluate_all, match_attribute_pairs,
    regimen_basis_analysis,
)

ROOT = Path(__file__).resolve().parent.parent
QWEN_211 = ROOT / "results" / "schema_2.1_gen2.1.1" / "report_rules_qwen3.5-4b_seed42.json"
TEXT = ("Dernière prise de sertraline 100 mg hier. Poursuite de la sertraline sans interruption. "
        "Prend sertraline 50 mg le soir.")
_SENTS = ["Dernière prise de sertraline 100 mg hier.", "Poursuite de la sertraline sans interruption.",
          "Prend sertraline 50 mg le soir."]
S1, S2, S3 = ((TEXT.index(x), TEXT.index(x) + len(x)) for x in _SENTS)
M1, M2, M3 = (TEXT.index("sertraline", s[0]) for s in (S1, S2, S3))


def prise(rb, ev=None, span=None, **fields):
    e = {"type": "Prise", "medication": "sertraline", "negated": False, "dose": None,
         "quantity": None, "frequency": None, "date": None, "since": None, "adherence": None,
         "regimen_basis": rb, **fields}
    if ev is not None:
        e["evidence"] = {"start": ev[0], "end": ev[1], "text": TEXT[ev[0]:ev[1]]}
    if span is not None:
        e["medication_span"] = {"start": span, "end": span + 10}
    return e


def rb_result(preds, gold):
    """(accuracy, confusion, n_ambiguous) pour regimen_basis."""
    a = attribute_agreement([preds], [gold])["regimen_basis"]
    return a["accuracy"], a["confusion"], a["n_ambiguous"]


def test_version():
    assert EVALUATOR_VERSION == "1.1.0"


# --- cas synth_v2_s42_0027 : la bonne phrase l'emporte, quel que soit l'ordre ----

GOLD_27 = [prise("reported_actual", S1, M1, dose="100 mg", date="hier")]
PREDS_27 = [prise("reported_actual", S1, M1, dose="100 mg"), prise(None, S2, M1)]


def test_prediction_order_reversed():
    assert rb_result(PREDS_27, GOLD_27) == rb_result(PREDS_27[::-1], GOLD_27) == (
        1.0, {"reported_actual -> reported_actual": 1}, 0)


def test_reference_order_reversed():
    gold = GOLD_27 + [prise(None, S3, M3, dose="50 mg", frequency="le soir")]
    preds = PREDS_27 + [prise(None, S3, M3, dose="50 mg", frequency="le soir")]
    base = rb_result(preds, gold)
    assert base == rb_result(preds, gold[::-1]) == rb_result(preds[::-1], gold[::-1])
    assert base[0] == 1.0


def test_several_intakes_of_same_drug_matched_by_sentence():
    gold = [prise("reported_actual", S1, M1), prise(None, S3, M3)]
    preds = [prise(None, S3, M3), prise("reported_actual", S1, M1)]
    pairs = {r["gold"]["evidence"]["start"]: r["pred"]["evidence"]["start"]
             for r in match_attribute_pairs([preds], [gold])}
    assert pairs == {S1[0]: S1[0], S3[0]: S3[0]}


def test_regimen_basis_value_never_used_to_choose():
    g = prise("prescribed", S1, M1)
    a, b = prise("prescribed", S1, M1), prise("reported_actual", S1, M1)
    assert _pair_cost(g, a, ("regimen_basis",)) == _pair_cost(g, b, ("regimen_basis",))


# --- doublons et ambiguïtés -------------------------------------------------------

def test_exact_duplicates_are_not_ambiguous():
    preds = [prise("reported_actual", S1, M1), prise("reported_actual", S1, M1)]
    assert rb_result(preds, GOLD_27) == (1.0, {"reported_actual -> reported_actual": 1}, 0)


def test_duplicates_differing_only_by_value_are_ambiguous():
    """Indiscernables hors regimen_basis : le choix serait arbitraire -> exclu, compté."""
    preds = [prise("reported_actual", S1, M1), prise(None, S1, M1)]
    for p in (preds, preds[::-1]):
        acc, confusion, n_amb = rb_result(p, GOLD_27)
        assert (acc, confusion, n_amb) == (None, {}, 1)
    res = regimen_basis_analysis({"X": [preds]}, [GOLD_27])["extractors"]["X"]
    assert (res["n_matched"], res["n_ambiguous"], res["n_evaluated"], res["n_unmatched_reference"]) == (1, 1, 0, 0)


def test_ambiguous_references_without_positions():
    gold = [prise("prescribed"), prise("reported_actual")]
    preds = [prise("prescribed")]
    for g in (gold, gold[::-1]):
        assert rb_result(preds, g) == (None, {}, 1)


# --- ambiguïtés au niveau du groupe -------------------------------------------------------

def bare(rb, **fields):
    """Événement sans aucune position ni evidence (cas minimal de la revue)."""
    return {"type": "Prise", "medication": "X", "negated": False, "regimen_basis": rb, **fields}


def rb_counts(preds, gold):
    """(n_matched, n_ambiguous, n_evaluated, n_unmatched_reference, accuracy, confusion)."""
    e = regimen_basis_analysis({"X": [preds]}, [gold])["extractors"]["X"]
    conf = {f"{g} -> {p}": n for g, row in e["report"]["confusion"].items() for p, n in row.items() if n}
    return (e["n_matched"], e["n_ambiguous"], e["n_evaluated"], e["n_unmatched_reference"],
            e["report"]["accuracy"], conf)


def all_orders(preds, gold):
    """Résultats pour toutes les permutations des prédictions et des références."""
    return {repr(rb_counts(list(p), list(g)))
            for p in itertools.permutations(preds) for g in itertools.permutations(gold)}


def test_review_minimal_case_both_pairs_ambiguous():
    gold = [bare("prescribed"), bare("prescribed")]
    preds = [bare("prescribed"), bare("reported_actual")]
    assert rb_counts(preds, gold) == rb_counts(preds[::-1], gold) == (2, 2, 0, 0, None, {})
    assert len(all_orders(preds, gold)) == 1


def test_two_by_two_indistinguishable():
    gold = [bare("prescribed"), bare("reported_actual")]
    preds = [bare("prescribed"), bare("reported_actual")]
    assert all_orders(preds, gold) == {repr((2, 2, 0, 0, None, {}))}


def test_identical_duplicates_with_identical_values_kept():
    for n in (2, 3, 4):
        gold, preds = [bare("prescribed")] * n, [bare("prescribed")] * n
        assert rb_counts(preds, gold) == (n, 0, n, 0, 1.0, {"prescribed -> prescribed": n})
    # valeurs identiques des deux côtés mais différentes entre elles : résultat certain
    gold, preds = [bare("prescribed")] * 2, [bare("reported_actual")] * 2
    assert rb_counts(preds, gold) == (2, 0, 2, 0, 0.0, {"prescribed -> reported_actual": 2})


def test_three_or_more_events():
    gold = [bare("prescribed")] * 3
    preds = [bare("prescribed"), bare("prescribed"), bare("reported_actual")]
    assert all_orders(preds, gold) == {repr((3, 3, 0, 0, None, {}))}
    gold4 = [bare("prescribed"), bare("prescribed"), bare(None), bare("reported_actual")]
    preds4 = [bare(None), bare("prescribed"), bare("prescribed"), bare("prescribed")]
    assert all_orders(preds4, gold4) == {repr((4, 4, 0, 0, None, {}))}


def test_different_numbers_of_references_and_predictions():
    # plus de références que de prédictions
    assert all_orders([bare("prescribed"), bare("reported_actual")],
                      [bare("prescribed"), bare("prescribed"), bare("reported_actual")]) == {
        repr((2, 2, 0, 1, None, {}))}
    # plus de prédictions que de références
    assert all_orders([bare("prescribed"), bare("prescribed"), bare("reported_actual")],
                      [bare("prescribed")]) == {repr((1, 1, 0, 0, None, {}))}
    # valeurs uniformes : effectifs différents mais résultat certain
    assert all_orders([bare("prescribed")], [bare("prescribed")] * 3) == {
        repr((1, 0, 1, 2, 1.0, {"prescribed -> prescribed": 1}))}
    assert all_orders([bare("prescribed")] * 3, [bare("reported_actual")]) == {
        repr((1, 0, 1, 0, 0.0, {"reported_actual -> prescribed": 1}))}


def test_partial_ambiguity_keeps_clearly_identified_pair():
    gold = [prise("reported_actual", S1, M1), prise("prescribed"), prise(None)]
    preds = [prise("reported_actual", S1, M1), prise("prescribed"), prise("prescribed")]
    assert all_orders(preds, gold) == {
        repr((3, 2, 1, 0, 1.0, {"reported_actual -> reported_actual": 1}))}


def test_arbitrary_earlier_choice_taints_later_pair():
    """Le choix arbitraire au premier niveau laisse une référence libre dont
    l'identité dépend de l'ordre : sa paire ultérieure (coût plus élevé) est
    elle aussi ambiguë, au lieu d'être tantôt juste, tantôt fausse."""
    gold = [prise("prescribed", dose="5 mg"), prise("reported_actual", dose="5 mg")]
    preds = [prise("prescribed", dose="5 mg"), prise("prescribed", dose="10 mg")]
    assert all_orders(preds, gold) == {repr((2, 2, 0, 0, None, {}))}
    # sans choix arbitraire au premier niveau (valeurs uniformes), rien n'est contaminé
    gold = [prise("prescribed", dose="5 mg"), prise("prescribed", dose="5 mg")]
    assert all_orders(preds, gold) == {repr((2, 0, 2, 0, 1.0, {"prescribed -> prescribed": 2}))}


def _random_group(rng):
    values = ("prescribed", "reported_actual", None)

    def ev():
        kw = {"dose": rng.choice(("5 mg", "10 mg"))}
        if rng.random() < 0.5:
            s = rng.choice(((S1, M1), (S2, M2), (S3, M3)))
            return prise(rng.choice(values), s[0], s[1], **kw)
        return prise(rng.choice(values), **kw)

    return [ev() for _ in range(rng.randint(1, 3))], [ev() for _ in range(rng.randint(0, 3))]


def _full_metrics(preds, gold):
    e = regimen_basis_analysis({"X": [preds]}, [gold])["extractors"]["X"]
    return (json.dumps(e, sort_keys=True, default=str),
            json.dumps(attribute_agreement([preds], [gold]), sort_keys=True))


def test_exhaustive_permutations_small_groups():
    """Groupes aléatoires de 1 à 3 références et 0 à 3 prédictions : toutes les
    permutations donnent exactement les mêmes accuracy, macro-F1, matrice de
    confusion, n_ambiguous, n_evaluated (et le reste de l'analyse)."""
    rng = random.Random(2026)
    for _ in range(300):
        preds, gold = _random_group(rng)
        results = {_full_metrics(list(p), list(g))
                   for p in itertools.permutations(preds) for g in itertools.permutations(gold)}
        assert len(results) == 1, (preds, gold)


# --- positions absentes --------------------------------------------------------------

def test_missing_positions_fall_back_on_other_attributes():
    gold = [prise("reported_actual", S1, M1, dose="100 mg"), prise(None, S3, M3, dose="50 mg")]
    preds = [prise(None, dose="50 mg"), prise("reported_actual", dose="100 mg")]
    for p in itertools.permutations(preds):
        assert rb_result(list(p), gold) == (1.0, {"None -> None": 1, "reported_actual -> reported_actual": 1}, 0)


def test_known_positions_preferred_over_missing():
    preds = [prise(None), prise("reported_actual", S1, M1)]
    assert rb_result(preds, GOLD_27)[0] == 1.0
    assert rb_result(preds[::-1], GOLD_27)[0] == 1.0


def test_evidence_text_used_when_positions_missing():
    gold = [prise("reported_actual", S1, M1), prise(None, S2, M2)]
    preds = [prise(None), prise("reported_actual")]
    preds[0]["evidence"] = {"start": None, "end": None, "text": TEXT[S2[0]:S2[1]]}
    preds[1]["evidence"] = TEXT[S1[0]:S1[1]]  # chaîne seule
    for p in (preds, preds[::-1]):
        assert rb_result(p, gold)[0] == 1.0


# --- invariance des métriques après permutation ----------------------------------------

def _permute(docs, rng):
    return [rng.sample(d, len(d)) for d in docs]


def test_metrics_invariant_under_random_permutations():
    rng = random.Random(1)
    gold = [GOLD_27 + [prise(None, S3, M3)], [prise("prescribed")]]
    preds = [PREDS_27 + [prise("reported_actual", S3, M3)],
             [prise("prescribed"), prise(None), prise("reported_actual", dose="5 mg")]]
    ref = regimen_basis_analysis({"X": preds}, gold)
    ref_modes = evaluate_all(preds, gold)
    for _ in range(50):
        p2, g2 = _permute(preds, rng), _permute(gold, rng)
        assert regimen_basis_analysis({"X": p2}, g2)["extractors"] == ref["extractors"]
        assert evaluate_all(p2, g2) == ref_modes


@pytest.mark.skipif(not QWEN_211.exists(), reason="rapport archivé absent")
def test_archived_qwen_predictions_order_independent():
    """Reproduit le constat de revue (0.4394 / 0.4242 avec l'évaluateur 1.0.0)."""
    r = json.loads(QWEN_211.read_text(encoding="utf-8"))
    gold = [d["gold"] for d in r["documents"]]
    preds = [d["predictions"]["LLM (qwen3.5:4b)"] for d in r["documents"]]

    def acc(p, g):
        e = regimen_basis_analysis({"Q": p}, g)["extractors"]["Q"]
        return e["report"]["accuracy"], e["report"]["macro_f1"], e["n_ambiguous"]

    expected = acc(preds, gold)
    assert expected[0] == pytest.approx(29 / 66) and expected[2] == 0
    assert acc([p[::-1] for p in preds], gold) == expected
    assert acc(preds, [g[::-1] for g in gold]) == expected
    rng = random.Random(7)
    for _ in range(20):
        assert acc(_permute(preds, rng), _permute(gold, rng)) == expected

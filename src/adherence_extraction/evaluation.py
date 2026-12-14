"""Évaluation comparative (Precision, Recall, F1).

Critère de correspondance : un événement prédit est un vrai positif s'il a le
même ``type`` et le même ``medication`` (insensible à la casse, ``None``
accepté et comparé à ``None``) qu'un événement gold **du même document** non
encore apparié. Appariement glouton, dans l'ordre des prédictions.

Les autres attributs (dose, négation, motif...) ne sont pas pris en compte ici.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

from adherence_extraction.utils import normalize_medication

EVENT_TYPES = ("Prescription", "Prise", "Interruption")

Events = List[Dict]
# Un seul document (liste d'événements) ou un corpus (une liste par document)
EventsInput = Union[Events, Sequence[Events]]


def _is_corpus(x: EventsInput) -> bool:
    return any(isinstance(item, (list, tuple)) for item in x)


def _match_key(event: Dict) -> tuple:
    med: Optional[str] = event.get("medication")
    return (event.get("type"), normalize_medication(med) if med else None)


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """P/R/F1 sans division par zéro.

    Convention : s'il n'y a ni prédiction ni gold (tp = fp = fn = 0), il n'y
    avait rien à trouver et rien n'a été inventé, donc P = R = F1 = 1.0.
    Sinon, un dénominateur nul donne 0.0.
    """
    if tp + fp + fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _match_document(preds: Events, gold: Events, counts: Dict[str, Dict[str, int]]) -> None:
    """Apparie les événements d'un document et met à jour ``counts`` en place."""
    gold_keys = [_match_key(g) for g in gold]
    matched = [False] * len(gold)

    for p in preds:
        key = _match_key(p)
        counts.setdefault(key[0], {"tp": 0, "fp": 0, "fn": 0})
        for j, gk in enumerate(gold_keys):
            if not matched[j] and gk == key:
                matched[j] = True
                counts[key[0]]["tp"] += 1
                break
        else:
            counts[key[0]]["fp"] += 1

    for gk, ok in zip(gold_keys, matched):
        if not ok:
            counts.setdefault(gk[0], {"tp": 0, "fp": 0, "fn": 0})
            counts[gk[0]]["fn"] += 1


def evaluate(predictions: EventsInput, gold: EventsInput) -> Dict:
    """Calcule Precision / Recall / F1 global (micro) et par type d'événement.

    Args:
        predictions: événements prédits, soit une liste de dicts (un document),
            soit une liste de listes (un corpus, une liste par document).
        gold: annotations de référence, même forme que ``predictions``.

    Returns:
        ``{"overall": {...}, "macro": {...}, "by_type": {type: {...}}, "counts": {...}}``
        où chaque bloc de métriques contient ``precision``, ``recall``, ``f1`` et
        ``by_type``/``counts`` donnent aussi ``tp``, ``fp``, ``fn``,
        ``n_pred``, ``n_gold``.
    """
    if _is_corpus(predictions) or _is_corpus(gold):
        pred_docs, gold_docs = list(predictions), list(gold)
        if len(pred_docs) != len(gold_docs):
            raise ValueError(
                f"Nombre de documents différent : {len(pred_docs)} prédits vs {len(gold_docs)} gold"
            )
    else:
        pred_docs, gold_docs = [list(predictions)], [list(gold)]

    # Les trois types attendus figurent toujours dans le résultat, même à zéro
    counts: Dict[str, Dict[str, int]] = {t: {"tp": 0, "fp": 0, "fn": 0} for t in EVENT_TYPES}
    for preds, golds in zip(pred_docs, gold_docs):
        _match_document(list(preds), list(golds), counts)

    by_type: Dict[str, Dict] = {}
    for ev_type, c in counts.items():
        by_type[ev_type] = {
            **_prf(c["tp"], c["fp"], c["fn"]),
            **c,
            "n_pred": c["tp"] + c["fp"],
            "n_gold": c["tp"] + c["fn"],
        }

    tp = sum(c["tp"] for c in counts.values())
    fp = sum(c["fp"] for c in counts.values())
    fn = sum(c["fn"] for c in counts.values())

    macro = {
        m: sum(by_type[t][m] for t in EVENT_TYPES) / len(EVENT_TYPES)
        for m in ("precision", "recall", "f1")
    }

    return {
        "overall": _prf(tp, fp, fn),  # micro-moyenne
        "macro": macro,               # moyenne non pondérée sur les 3 types
        "by_type": by_type,
        "counts": {
            "tp": tp, "fp": fp, "fn": fn,
            "n_pred": tp + fp, "n_gold": tp + fn,
            "n_documents": len(pred_docs),
        },
    }
